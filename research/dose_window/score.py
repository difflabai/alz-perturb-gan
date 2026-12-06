"""Score dose forecasts and measure the cost of directly verifying a sustained crossing."""

import itertools
import json

import numpy as np
import pandas as pd

from prepare import ANCHORS, DESIGN, DOSES, MISSING, RESPONSES, ROOT, write

METHODS = [
    "median",
    "lower",
    "upper",
    "linear",
    "pchip",
    "ridge",
    "primary",
    "challenger",
]


def first_crossing(low):
    starts = np.flatnonzero(low[:-1] & low[1:])
    return int(starts[0]) if len(starts) else -1


def verify_crossing(anchors, read_middle, order):
    # Every possible adjacent pair contains exactly one of the four known anchors.
    queried = 0
    for i in order:
        if not (anchors[i - 1] or anchors[i + 1]):
            continue
        queried += 1
        if read_middle(i):
            return (i - 1 if anchors[i - 1] else i), queried
    return -1, queried


def exhaustive():
    for bits in itertools.product([False, True], repeat=7):
        low = np.array(bits)
        anchors = {i: bits[i] for i in ANCHORS}
        expected = first_crossing(low)
        for order in itertools.permutations(MISSING):
            actual, count = verify_crossing(anchors, low.__getitem__, order)
            if (
                (actual < 0) != (expected < 0)
                or not 0 <= count <= 3
                or (order == tuple(MISSING) and actual != expected)
            ):
                raise AssertionError("adaptive screening rule failed")


def score():
    exhaustive()
    inputs = pd.read_csv(ROOT / "reserved_inputs.csv").set_index("point")
    outcomes = pd.read_csv(ROOT / "reserved_outcomes.csv").set_index("point")
    if set(inputs.index) != set(outcomes.index):
        raise ValueError("mismatched evaluation parents")
    truth = inputs.join(outcomes, validate="one_to_one")
    frozen = pd.read_csv(ROOT / "forecasts.csv")
    values = (
        outcomes.rename(columns={f"r{i}": i for i in MISSING})
        .rename_axis(columns="index")
        .stack()
        .rename("observed")
        .reset_index()
    )
    scored = frozen.merge(values, validate="one_to_one", on=["point", "index"])
    if (
        len(scored) != len(truth) * len(MISSING)
        or not np.isfinite(scored[METHODS + ["observed"]]).all().all()
    ):
        raise ValueError("incomplete frozen dose scores")
    write(scored, ROOT / "scored.csv")
    floor = DESIGN["threshold"]
    curves = []
    cost = []
    for point, rows in scored.groupby("point", sort=True):
        rows = rows.set_index("index").loc[MISSING]
        obs = truth.loc[point, RESPONSES].to_numpy(dtype=float)
        low = obs <= floor
        anchors = {i: low[i] for i in ANCHORS}
        measured = first_crossing(low)
        for m in METHODS:
            pred = obs.copy()
            pred[MISSING] = rows[m].to_numpy()
            estimated = first_crossing(pred <= floor)
            curves.append(
                {
                    "point": point,
                    "scaffold": truth.at[point, "scaffold"],
                    "method": m,
                    "observed_index": measured,
                    "predicted_index": estimated,
                    "observed_uM": DOSES[measured] if measured >= 0 else None,
                    "predicted_uM": DOSES[estimated] if estimated >= 0 else None,
                    "compound_mae": abs(obs[MISSING] - pred[MISSING]).mean(),
                }
            )
        for policy, order in [
            ("ascending", MISSING),
            *[
                (m, list(rows[m].sort_values(kind="stable").index))
                for m in ["linear", "pchip", "ridge", "primary", "challenger"]
            ],
        ]:
            found, needed = verify_crossing(anchors, low.__getitem__, order)
            if (found < 0) != (measured < 0) or (
                policy == "ascending" and found != measured
            ):
                raise ValueError("assay verification disagrees with the complete curve")
            cost.append(
                {
                    "point": point,
                    "policy": policy,
                    "extra_doses": needed,
                    "total_doses": 4 + needed,
                    "any_sustained_crossing": measured >= 0,
                    "verified_pair_start_uM": DOSES[found] if found >= 0 else None,
                }
            )
    curves = pd.DataFrame(curves)
    cost = pd.DataFrame(cost)
    write(curves, ROOT / "onsets.csv")
    write(cost, ROOT / "assay_cost.csv")
    errors = curves.pivot(
        index=["point", "scaffold"], columns="method", values="compound_mae"
    )[METHODS]
    groups = errors.groupby(level="scaffold")
    sizes = groups.size().to_numpy()
    picks = np.random.default_rng(261206).integers(len(sizes), size=(4000, len(sizes)))
    means = (
        groups.sum().to_numpy()[picks].sum(axis=1) / sizes[picks].sum(axis=1)[:, None]
    )
    diff = means[:, METHODS.index("primary"), None] - means
    out = []
    for j, m in enumerate(METHODS):
        t = curves[curves.method.eq(m)]
        present = t.observed_index.ge(0)
        alert = t.predicted_index.ge(0)
        lo, hi = np.quantile(diff[:, j], [0.025, 0.975])
        out.append(
            {
                "method": m,
                "parents": len(t),
                "scaffolds": len(sizes),
                "mae": t.compound_mae.mean(),
                "equal_scaffold_mae": groups.mean()[m].mean(),
                "primary_minus_method": (errors.primary - errors[m]).mean(),
                "paired_lo": lo,
                "paired_hi": hi,
                "observed_sustained": int(present.sum()),
                "true_positive": int((alert & present).sum()),
                "false_positive": int((alert & ~present).sum()),
                "missed": int((~alert & present).sum()),
                "correct_onset_including_absence": int(
                    t.observed_index.eq(t.predicted_index).sum()
                ),
                "correct_onset_among_observed_events": int(
                    (present & t.observed_index.eq(t.predicted_index)).sum()
                ),
            }
        )
    results = pd.DataFrame(out).set_index("method")
    write(results.reset_index(), ROOT / "comparison.csv")
    pooled = (
        cost.groupby("policy")
        .agg(
            parents=("point", "size"),
            extra_doses=("extra_doses", "sum"),
            measured_doses=("total_doses", "sum"),
            mean_measured_doses=("total_doses", "mean"),
        )
        .reset_index()
    )
    pooled["full_grid_doses"] = 7 * pooled.parents
    pooled["saved_doses"] = pooled.full_grid_doses - pooled.measured_doses
    write(pooled, ROOT / "verification.csv")
    by_policy = cost.pivot(index="point", columns="policy", values="total_doses")
    disclosure = {
        "complete_development": len(pd.read_csv(ROOT / "development.csv")),
        "reserved_parents": len(truth),
        "reserved_scaffolds": len(sizes),
        "largest_reserved_scaffold": int(sizes.max()),
        "floor": floor,
        "primary_pass": bool(
            (
                results.loc["primary", "mae"]
                < results.loc[
                    [m for m in METHODS if m not in ["primary", "challenger"]], "mae"
                ]
            ).all()
            and results.at["primary", "missed"] <= results.at["linear", "missed"]
        ),
        "primary_queries_fewer_than_ascending": int(
            (by_policy.primary < by_policy.ascending).sum()
        ),
        "primary_queries_more_than_ascending": int(
            (by_policy.primary > by_policy.ascending).sum()
        ),
    }
    (ROOT / "decision.json").write_text(json.dumps(disclosure, indent=2) + "\n")


if __name__ == "__main__":
    score()
