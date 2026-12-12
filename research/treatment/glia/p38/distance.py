"""Distance to the untreated reference, correcting for reuse of the same samples."""

from itertools import combinations

import numpy as np
import pandas as pd

from source import MAIN, normalize

TARGETS = ["MAPT", "HSPB1", "MAPK14", "MAPK11", "MAPKAPK2"]
KINDS = ("median", "quantile", "log")


def parts(x):
    return tuple(
        x.loc[:, x.columns.str.startswith(k)].to_numpy(dtype=float) for k in "CAL"
    )


def inner(x):
    n = x.shape[1]
    assert x.ndim == 2 and n >= 2 and np.isfinite(x).all()
    return (x.sum(1) ** 2 - (x * x).sum(1)) / (n * (n - 1))


def squared(x, y):
    return inner(x) + inner(y) - 2 * x.mean(1) * y.mean(1)


def decomposition(x):
    c, a, l = parts(x)
    d = a.mean(1) - c.mean(1)
    dl = l.mean(1) - c.mean(1)
    t = d - dl
    d2, dl2, t2 = squared(a, c), squared(l, c), squared(a, l)
    proj = d * t - a.var(axis=1, ddof=1) / a.shape[1]
    np.testing.assert_allclose(d2 - dl2, 2 * proj - t2, atol=1e-10)
    return pd.DataFrame(
        {
            "before": d2,
            "after": dl2,
            "displacement": t2,
            "projection": proj,
            "change": d2 - dl2,
            "ordinary_before": d * d,
            "ordinary_after": dl * dl,
            "ordinary_projection": d * t,
        },
        index=x.index,
    )


def summarize(stats):
    a = stats.mean()
    ratio = lambda x, y: x / y if y > 0 else np.nan
    return {
        "genes": len(stats),
        **a.to_dict(),
        "reduction": ratio(a.change, a.before),
        "ordinary_reduction": ratio(
            a.ordinary_before - a.ordinary_after, a.ordinary_before
        ),
        "fraction_projected": ratio(a.projection, a.before),
        "fraction_displaced": ratio(a.displacement, a.before),
        "proteins_closer": int((stats.change > 0).sum()),
    }


def permutation(x):
    t = x.columns[~x.columns.str.startswith("C")].tolist()
    assert len(t) == 6
    out = []
    for o in combinations(t, 3):
        order = [
            *x.columns[x.columns.str.startswith("C")],
            *o,
            *[i for i in t if i not in o],
        ]
        z = x[order].set_axis(MAIN, axis=1)
        out.append(
            {"as_untreated": " ".join(o), "change": decomposition(z).change.mean()}
        )
    pool = pd.DataFrame(out)
    assert len(pool) == 20 and out[0]["as_untreated"] == "A1 A2 A3"
    pool["rank"] = pool.change.rank(ascending=False, method="max")
    return pool


def global_change(raw, kind):
    x = normalize(raw[MAIN], kind)
    stats = decomposition(x)
    full = summarize(stats)
    perms = permutation(x)
    np.testing.assert_allclose(full["change"], perms.change.iloc[0])
    primary = perms["rank"].iloc[0]
    drop = stats.change.abs().idxmax()
    variants = [
        {
            "omit": s,
            **summarize(decomposition(normalize(raw[MAIN].drop(columns=s), kind))),
        }
        for s in MAIN
    ]
    variants.append(
        {"omit": "protein " + str(drop), **summarize(stats.drop(index=drop))}
    )
    omission = pd.DataFrame(variants)
    ok = full["reduction"] >= 0.25 and primary == 1 and (omission.change > 0).all()
    return (
        {
            **full,
            "reference_rank": primary,
            "reference_p": primary / 20,
            "min_change": omission.change.min(),
            "max_change": omission.change.max(),
            "passes": ok,
        },
        perms,
        omission,
    )


def treated_control(raw, kind):
    # Only compare the single treated control on the same set of measured symbols.
    complete = raw[raw.X.gt(0)].dropna()
    x = normalize(complete, kind)
    c, a, l = parts(x)
    ctrl = x.X.to_numpy()
    dx = ctrl - c.mean(1)
    da = l.mean(1) - a.mean(1)
    group = {
        "genes": len(x),
        "cosine": dx @ da / (np.linalg.norm(dx) * np.linalg.norm(da)),
        "same_sign": int((dx * da > 0).sum()),
        "control_displacement": (dx**2).mean(),
        "disease_displacement": (da**2).mean(),
        "adjusted_change": np.mean(
            (a.mean(1) - c.mean(1)) ** 2 - (l.mean(1) - ctrl) ** 2
        ),
    }
    rows = []
    for g in TARGETS:
        if g not in x.index:
            rows.append({"symbol": g, "available": False})
            continue
        k = x.index.get_loc(g)
        rows.append(
            {
                "symbol": g,
                "available": True,
                "disease": a[k].mean() - c[k].mean(),
                "drug_disease": da[k],
                "drug_control": dx[k],
                "difference": da[k] - dx[k],
                **x.loc[g].to_dict(),
            }
        )
    return group, pd.DataFrame(rows)
