"""Estimate arm contrasts, baseline interactions and overlap from the original workbook."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, linprog
from scipy.spatial import Delaunay, distance
from scipy.stats import t

from trial import DESIGN, ROOT, participants

FEATURES = ["before", "covariate"]


def robust_contrast(x, y, contrast):
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    bread = np.linalg.inv(x.T @ x)
    leverage = np.sum((x @ bread) * x, axis=1)
    errors = (y - x @ beta) / (1 - leverage)
    influence = (x @ bread @ contrast) * errors
    estimate = contrast @ beta
    width = t.ppf(0.975, len(y) - len(beta)) * np.linalg.norm(influence)
    return dict(estimate=estimate, lower95=estimate - width, upper95=estimate + width)


def effect_rows(data, active, comparator):
    both = data[data.arm.isin([active, comparator])]
    treated = both.arm.eq(active).to_numpy(dtype=float)
    intercept = np.ones(len(both))
    simple = np.column_stack([intercept, treated])
    centered = both[FEATURES] - both[FEATURES].mean()
    adjusted = np.column_stack([simple, centered])
    outcome = both.after.to_numpy()
    rows = []
    for name, x, y in [
        ("follow-up", simple, outcome),
        ("change", simple, outcome - both.before),
        ("ANCOVA", adjusted, outcome),
    ]:
        contrast = np.eye(x.shape[1])[1]
        rows.append(dict(analysis=name, **robust_contrast(x, y, contrast)))
    interaction = np.column_stack([adjusted, treated * centered.before])
    rows.append(
        dict(
            analysis="interaction per baseline point",
            **robust_contrast(interaction, outcome, np.eye(5)[-1]),
        )
    )
    for q in [0.25, 0.75]:
        v = both.loc[both.arm.eq(comparator), "before"].quantile(q)
        contrast = np.array([0, 1, 0, 0, v - both.before.mean()])
        rows.append(
            dict(
                analysis=f"contrast at comparison-arm quantile {q}",
                baseline=v,
                within_treated_baseline_range=bool(
                    both.loc[both.arm.eq(active), "before"].min()
                    <= v
                    <= both.loc[both.arm.eq(active), "before"].max()
                ),
                **robust_contrast(interaction, outcome, contrast),
            )
        )
    return [dict(active=active, comparator=comparator, **r) for r in rows]


def match(data, active, comparator):
    a = data[data.arm.eq(active)]
    c = data[data.arm.eq(comparator)]
    location, scale = c[FEATURES].mean(), c[FEATURES].std(ddof=0)
    ca = ((c[FEATURES] - location) / scale).to_numpy()
    aa = ((a[FEATURES] - location) / scale).to_numpy()
    inside = Delaunay(ca).find_simplex(aa, tol=1e-10) >= 0
    cost = distance.cdist(aa[inside], ca, metric="sqeuclidean")
    i, j = linear_sum_assignment(cost)
    left, right = a.iloc[np.flatnonzero(inside)[i]], c.iloc[j]
    differences = (left.after - left.before).to_numpy() - (
        right.after - right.before
    ).to_numpy()
    # Multiple pairings can minimize baseline distance. Bound the outcome
    # contrast on that entire minimum-cost face of the assignment problem.
    change_a = (a.after - a.before).to_numpy()[inside]
    change_c = (c.after - c.before).to_numpy()
    gain = change_a[:, None] - change_c[None, :]
    if cost.shape[0] > cost.shape[1]:
        cost, gain = cost.T, gain.T
    n, m = cost.shape
    optimum = float(np.sum((aa[inside][i] - ca[j]) ** 2))
    equalities = np.vstack([np.kron(np.eye(n), np.ones((1, m))), cost.ravel()])
    constraints = dict(
        A_eq=equalities,
        b_eq=[*np.ones(n), optimum],
        A_ub=np.tile(np.eye(m), (1, n)),
        b_ub=np.ones(m),
        bounds=(0, 1),
    )
    limits = []
    for sign in [1, -1]:
        solution = linprog(sign * gain.ravel(), **constraints, method="highs")
        if not solution.success:
            raise RuntimeError("Could not bound equivalent baseline matches")
        limits.append(sign * solution.fun / n)
    return dict(
        active=active,
        comparator=comparator,
        minimum_total_squared_distance=optimum,
        tied_change_min=limits[0],
        tied_change_max=limits[1],
        total_active=len(a),
        controls=len(c),
        inside=int(inside.sum()),
        pairs=len(i),
        mean_distance=np.linalg.norm(aa[inside][i] - ca[j], axis=1).mean(),
        matched_change_difference=differences.mean(),
    )


def main():
    data = participants()
    comparisons = [(a, "control") for a in sorted(set(data.arm) - {"control"})]
    if "multilevel" in set(data.arm):
        comparisons.append(("multilevel", "partial"))
    arms = data.groupby("arm").agg(
        n=("key", "size"),
        before=("before", "mean"),
        after=("after", "mean"),
        covariate=("covariate", "mean"),
    )
    arms["mean_change"] = arms.after - arms.before
    arms.to_csv(ROOT / "arms.csv", float_format="%.12g")
    effects = [r for a, c in comparisons for r in effect_rows(data, a, c)]
    pd.DataFrame(effects).to_csv(
        ROOT / "effects.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame([match(data, a, c) for a, c in comparisons]).to_csv(
        ROOT / "overlap.csv", index=False, float_format="%.12g"
    )
    extra = []
    for specification in DESIGN["secondary"]:
        for name, group in data.groupby("arm"):
            end = group[specification["end"]]
            if "start" in specification:
                observed = specification["direction"] * (
                    end - group[specification["start"]]
                )
            elif "event" in specification:
                observed = end.eq(specification["event"]).where(end.notna())
            else:
                observed = end
            extra.append(
                dict(
                    outcome=specification["outcome"],
                    arm=name,
                    n=observed.count(),
                    mean=observed.mean(),
                    total=observed.sum(),
                )
            )
    pd.DataFrame(extra).to_csv(
        ROOT / "secondary.csv", index=False, float_format="%.12g"
    )
    if "randomized" in DESIGN:
        limits = []
        for a, c in comparisons:

            def bounds(name):
                group = data[data.arm.eq(name)]
                n = DESIGN["randomized"][name]
                return (group.after.sum() + (n - len(group)) * np.array([0, 15])) / n

            al, ah = bounds(a)
            cl, ch = bounds(c)
            limits.append(dict(active=a, comparator=c, worst=al - ch, best=ah - cl))
        pd.DataFrame(limits).to_csv(
            ROOT / "attrition.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    main()
