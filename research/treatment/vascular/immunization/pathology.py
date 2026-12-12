"""Paired, small-sample tests of the direction selected in the Seattle cohort."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from source_trial import GROUPS, HIGH, LOW, match, save, verify
from spot_counts import HOME, LIPID, MYELOID, PANEL, VIEWS, extract, models, selected

MAIN = "separate 3000"
SIMPLE = [
    "direct",
    "empirical",
    "PLA2G7",
    "lipid",
    "negative homeostatic",
    "lipid minus homeostatic",
    "myeloid",
]
DRAWS = 5000
SHUFFLES = 20000


def scores(x, m):
    if not x.index.is_unique or m.duplicated(["method", "step"]).any():
        raise ValueError("Nonunique participants or signatures")
    fixed = {
        "lipid": x[LIPID].mean(axis=1),
        "negative homeostatic": -x[HOME].mean(axis=1),
        "myeloid": x[MYELOID].mean(axis=1),
    }
    fixed["lipid minus homeostatic"] = fixed["lipid"] + fixed["negative homeostatic"]
    for name in ["PLA2G7", *LIPID, "APOE", "TREM2", "HPRT1", "TBP"]:
        fixed[name] = x[name]
    for _, r in m.iterrows():
        if r.method == "zero":
            continue
        label = r.method + (f" {int(r.step)}" if r.step else "")
        v = r[PANEL].to_numpy(float)
        fixed[label] = x[PANEL].to_numpy(float) @ (v / np.linalg.norm(v))
    out = pd.DataFrame(fixed, index=x.index)
    if out.shape[1] != 20 or not np.isfinite(out.to_numpy()).all():
        raise ValueError("Invalid score")
    return out


def normal(a):
    q = a - a.mean(axis=-2, keepdims=True)
    denom = np.linalg.norm(q, axis=-2, keepdims=True)
    return np.divide(
        q, denom, out=np.full_like(q, np.nan, dtype=float), where=denom > 1e-10
    )


def corr(a, b):
    # Rank individuals anew in each bootstrap sample or leave-one-out subset.
    x = normal(rankdata(a, axis=-2))
    y = normal(rankdata(b, axis=-2))
    return np.swapaxes(x, -2, -1) @ y


def adjusted(a, b, control):
    cov = rankdata(control)
    z = np.column_stack([np.ones(len(cov)), cov])

    def residual(d):
        q = rankdata(d, axis=0)
        return normal(q - z @ np.linalg.lstsq(z, q, rcond=None)[0])

    return residual(a).T @ residual(b)


def permute(a, b, n=SHUFFLES):
    p = corr(a, b)
    rng = np.random.default_rng(902)
    index = np.array([rng.permutation(len(b)) for _ in range(n)])
    u = normal(rankdata(a, axis=0))
    v = normal(rankdata(b, axis=0))
    distribution = np.abs(u.T @ v[index])
    high = np.nanmax(distribution, axis=(1, 2))
    cut = np.abs(p) - 1e-12
    one = (1 + (distribution >= cut).sum(0)) / (n + 1)
    family = (1 + (high[:, None, None] >= cut).sum(0)) / (n + 1)
    return np.where(np.isfinite(p), one, np.nan), np.where(
        np.isfinite(p), family, np.nan
    )


def probability(x, extensive, n=DRAWS):
    low = x[~extensive]
    high = x[extensive]
    if min(len(low), len(high)) < 2:
        raise ValueError("Both groups required")
    rng = np.random.default_rng(3141)
    c = rng.integers(0, len(low), size=(n, len(low)))
    t = rng.integers(0, len(high), size=(n, len(high)))

    def one(i, j):
        z = j[:, :, None, :] - i[:, None, :, :]
        return ((z > 0) + 0.5 * (z == 0)).mean((1, 2))

    return one(low[None], high[None])[0], one(low[c], high[t])


def bounds(v):
    valid = v[np.isfinite(v)]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return lo, hi, len(valid)


def estimate(s, meta, library, view, n=DRAWS, reps=SHUFFLES):
    if (
        not s.index.equals(meta.index)
        or not s.index.equals(library.index)
        or not s.index.is_unique
    ):
        raise ValueError("Misalignment")
    use = meta.group.isin([LOW, HIGH])
    a = s.loc[use].to_numpy(float)
    c = meta.loc[use]
    endpoints = ["plaque", "titre", "survival"]
    b = c[endpoints].to_numpy(float)
    extensive = c.group.eq(HIGH).to_numpy()
    if (len(c), sum(extensive)) != (13, 7) or not np.isfinite(np.c_[a, b]).all():
        raise ValueError("Unclear groups or missing data")
    point = corr(a, b)
    rng = np.random.default_rng(3141)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    boot = corr(a[idx], b[idx])
    loo = np.array(
        [corr(np.delete(a, i, 0), np.delete(b, i, 0)) for i in range(len(a))]
    )
    auc, sim = probability(a, extensive, n)
    adjust = {
        "age": c.age,
        "sex": c.female,
        "months": c.survival,
        "abundance": s.loc[use, "myeloid"],
        "depth": library.loc[use],
    }
    sensitivity = {k: adjusted(a, b, v) for k, v in adjust.items()}
    if view == "all":
        single, family = permute(a, b[:, :2], reps)
    rows = []
    by_group = []
    for j, marker in enumerate(s):
        for k, endpoint in enumerate(endpoints):
            l, h, count = bounds(boot[:, j, k])
            z = loo[:, j, k]
            r = {
                "view": view,
                "marker": marker,
                "endpoint": endpoint,
                "people": len(c),
                "rho": point[j, k],
                "low": l,
                "high": h,
                "valid": count,
                "omit_min": z.min(),
                "omit_max": z.max(),
            }
            if view == "all" and k < 2:
                r.update(p=single[j, k], p_max=family[j, k])
            r.update({"adjust_" + name: arr[j, k] for name, arr in sensitivity.items()})
            rows.append(r)
        l, h, count = bounds(sim[:, j])
        row = {
            "view": view,
            "marker": marker,
            "higher_extensive": auc[j],
            "low": l,
            "high": h,
            "valid": count,
        }
        for group, name in zip(
            GROUPS,
            ["non_neurological", "nonimmunized", "limited", "extensive"],
            strict=True,
        ):
            row[name] = s.loc[meta.group == group, marker].mean()
        by_group.append(row)
    gains = []
    ix = s.columns.get_loc(MAIN)
    for k in SIMPLE:
        j = s.columns.get_loc(k)
        diff = point[ix, 0] - point[j, 0]
        l, h, count = bounds(boot[:, ix, 0] - boot[:, j, 0])
        gains.append(
            {
                "view": view,
                "method": k,
                "delta_rho": diff,
                "low": l,
                "high": h,
                "valid": count,
                "passes": bool(diff >= 0.05 and l > 0),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(by_group), pd.DataFrame(gains)


def judge(associations, prob, advantages):
    primary = associations[
        associations.marker.eq("lipid") & associations.endpoint.eq("plaque")
    ].set_index("view", verify_integrity=True)
    if set(primary.index) != set(VIEWS):
        raise ValueError("Missing sensitivity")
    p = primary.loc["all"]
    chance = prob[prob.view.eq("all")].set_index("marker", verify_integrity=True)
    gains = advantages.loc[advantages.view.eq("all")].set_index(
        "method", verify_integrity=True
    )
    if set(gains.index) != set(SIMPLE) or gains.passes.isna().any():
        raise ValueError("Incomplete comparators")
    rules = {
        "absolute_half": abs(p.rho) >= 0.5,
        "interval_excludes_zero": bool(p.low > 0 or p.high < 0),
        "omissions_same": bool(p.omit_min * p.rho > 0 and p.omit_max * p.rho > 0),
        "selections_same": bool((primary.rho * p.rho > 0).all()),
        "clearance_consistent": bool(
            p.rho * (chance.loc["lipid", "higher_extensive"] - 0.5) < 0
        ),
    }
    rules["directional_caution"] = all(rules.values())
    rules["model_advantage"] = bool(
        gains.passes.all() and chance.loc[MAIN, "higher_extensive"] < 0.5
    )
    return pd.DataFrame([rules])


def run(root, write):
    verify(root)
    meta, _ = match(root)
    agg = extract(root, meta)
    results = []
    for view in VIEWS:
        x, d = selected(agg, meta, view)
        s = scores(x, models())
        results.append(estimate(s, meta, d.library, view))
    a, b, g = [pd.concat(k, ignore_index=True) for k in zip(*results, strict=True)]
    test = judge(a, b, g)
    for name, t in [
        ("associations", a),
        ("ordering", b),
        ("model_gain", g),
        ("decision", test),
    ]:
        save(name + ".csv", t, write)
    print(
        a[a["view"].eq("all") & a.endpoint.eq("plaque")].round(4).to_string(index=False)
    )
    print(a[a.marker.eq("lipid")].round(4).to_string(index=False))
    print(b[b["view"].eq("all")].round(4).to_string(index=False))
    print(test.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.root, args.write)
