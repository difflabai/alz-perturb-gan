"""Compare existing predictions on the common, lowest-concentration donor panel."""

import argparse

import numpy as np
import pandas as pd

from donor_io import KEYS, MODELS, PANELS, read, save, study, validate


def rankdata(a):
    # Average ranks, including ties introduced by family resampling.
    a = np.asarray(a)
    return (
        1
        + (a[:, None, :] < a[:, :, None]).sum(axis=2)
        + 0.5 * ((a[:, None, :] == a[:, :, None]).sum(axis=2) - 1)
    )


def spearman(x, y):
    a = rankdata(x)
    b = rankdata(y)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    top = (a * b).sum(axis=1)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide(top, denom, out=np.full_like(top, np.nan), where=denom > 0)


def bootstrap(t):
    rng = np.random.default_rng(16121)
    f = sorted(t.family.unique())
    blocks = [np.flatnonzero(t.family == v) for v in f]
    sample = rng.integers(0, len(f), size=(2000, len(f)))
    groups = {}
    for r in sample:
        ids = np.concatenate([blocks[j] for j in r])
        groups.setdefault(len(ids), []).append(ids)
    allscores = []
    for order in groups.values():
        take = np.stack(order)
        y = t["median"].to_numpy()[take]
        vals = {m: spearman(t[m].to_numpy()[take], y) for m in MODELS}
        allscores.append(pd.DataFrame(vals))
    return pd.concat(allscores, ignore_index=True)


def quant(s):
    good = np.asarray(s)
    good = good[np.isfinite(good)]
    if len(good) == 0:
        return np.nan, np.nan, 0
    return *np.quantile(good, [0.025, 0.975]), len(good)


def review(t, label):
    rows = []
    rankings = []
    if not len(t):
        return rows, rankings
    boot = bootstrap(t)
    for name in MODELS:
        v = t.sort_values([name, "key"], ascending=[False, True]).copy()
        r = v[
            [
                "key",
                "name",
                "level",
                "family",
                "kind",
                "units",
                "above",
                "pg_above",
                "all_above",
                "median",
                "under_low",
            ]
        ].copy()
        r["method"] = name
        r["analysis"] = label
        r["rank"] = np.arange(1, len(v) + 1)
        r["score"] = v[name]
        rankings.append(r)
        k = r.iloc[:10] if len(v) >= 10 else r.iloc[:0]
        direct = float(
            spearman(t[name].to_numpy()[None, :], t["median"].to_numpy()[None, :])[0]
        )
        diff = direct - float(
            spearman(
                t["Regression"].to_numpy()[None, :], t["median"].to_numpy()[None, :]
            )[0]
        )
        lo, hi, n = quant(boot[name])
        first, last, pairs = quant(boot[name] - boot["Regression"])
        rows.append(
            {
                "analysis": label,
                "method": name,
                "drugs": len(t),
                "families": v.family.nunique(),
                "available": int(r.all_above.sum()),
                "picks": len(k),
                "common_with_regression": len(
                    set(k.key)
                    & set(
                        t.sort_values(["Regression", "key"], ascending=[False, True])
                        .head(len(k))
                        .key
                    )
                ),
                "found": int(k.all_above.sum()),
                "found_under": int((k.all_above.eq(True) & k.under_low.eq(True)).sum()),
                "rho": direct,
                "low": lo,
                "high": hi,
                "valid": n,
                "difference": diff,
                "difference_low": first,
                "difference_high": last,
                "paired": pairs,
                "names": "|".join(k.loc[k.all_above.eq(True), "name"]),
            }
        )
    return rows, rankings


def run(check):
    validate()
    f = read("planned.csv")
    selected = read("levels.csv")
    main = PANELS[study()]
    cohort = f[f.primary].sort_values(["key", "level"]).drop_duplicates("key")
    extra = selected[selected.primary][
        KEYS
        + [
            "units",
            "median",
            "above",
            "pg_above",
            "enough",
            "all_above",
            "under_low",
            "missing",
        ]
    ]
    t = cohort.merge(extra, on=KEYS, how="left", validate="1:1")
    t["use"] = np.select(
        [t.missing, t.enough.ne(True), t.family.isna()],
        ["no target cells", "few donors", "no frozen ranking"],
        default="shared",
    )
    save("comparison_set.csv", t, check)
    q = t[t.use.eq("shared")].copy()
    if not q.key.is_unique or q[MODELS + ["median"]].isna().any().any():
        raise ValueError("unfair comparison")
    a, r = review(q, "shared")
    if main == "myeloid":
        b, s = review(q[q.kind != "poscon"], "without controls")
        a += b
        r += s
    out = pd.DataFrame(a)
    save("models.csv", out, check)
    save("order.csv.gz", pd.concat(r, ignore_index=True), check)
    print(main, t.use.value_counts().to_dict())
    print(
        out.loc[
            out.analysis.eq("shared"),
            [
                "method",
                "available",
                "found",
                "rho",
                "difference_low",
                "difference_high",
                "names",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
