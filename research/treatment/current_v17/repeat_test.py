"""One prediction per drug, with paired bootstrap resampling of chemical groups."""

import argparse

import numpy as np
import pandas as pd

from repeat_measures import ALL, CORE, PLAN, cd, frozen, material, scores
from repeat_roster import DOSE, OUT, D, read, save

N = 2000
SEED = 20261220


def rank_matrix(x, w):
    """Weighted midranks, equivalent to expanding the resampled observations."""
    order = np.argsort(x, kind="stable")
    values = x[order]
    sort = w[:, order]
    start = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    if len(start) < len(order):
        counts = np.add.reduceat(sort, start, axis=1)
        rank = counts.cumsum(1) - counts * 0.5
        rank = rank[:, np.cumsum(np.r_[True, values[1:] != values[:-1]]) - 1]
    else:
        rank = sort.cumsum(1) - sort * 0.5
    restore = np.argsort(order)
    size = w.sum(1, keepdims=True)
    u = rank[:, restore] - 0.5 * size
    std = np.sqrt((u * u * w).sum(1, keepdims=True))
    return np.divide(u, std, out=np.full_like(u, np.nan), where=std > 0)


def resample(block, n=N):
    _, b = np.unique(np.asarray(block), return_inverse=True)
    m = b.max() + 1
    rng = np.random.default_rng(SEED)
    for begin in range(0, n, 48):
        size = min(48, n - begin)
        picks = rng.integers(0, m, size=(size, m)) + np.arange(size)[:, None] * m
        w = np.bincount(picks.ravel(), minlength=size * m).reshape(size, m)[:, b]
        if begin == 0:
            w = np.vstack([np.ones(len(b), dtype=int), w])
        yield w


def selected(order, w, k):
    if np.isscalar(k):
        k = np.full(len(w), k)
    return np.minimum(
        w[:, order],
        np.maximum(0, k[:, None] - (np.cumsum(w[:, order], axis=1) - w[:, order])),
    )


def bounds(x):
    v = x[1:]
    if not np.isfinite(v).any():
        return np.nan, np.nan
    return np.nanquantile(v, [0.025, 0.975])


def metrics(t, columns, targets, thresholds, n=N):
    """t is sorted by key. Use the same bootstrap sample for all rules and targets."""
    if t.key.duplicated().any() or not t.key.is_monotonic_increasing or not len(t):
        raise ValueError("One row per drug in key order")
    scores = {k: t[v].to_numpy(float) for k, v in columns.items()}
    target = {k: t[v].to_numpy(float) for k, v in targets.items()}
    if not np.isfinite(list(scores.values()) + list(target.values())).all():
        raise ValueError("Incomplete cohort")
    orders = {k: np.argsort(-x, kind="stable") for k, x in scores.items()}
    wins = {k: (v > thresholds[k]).astype(float) for k, v in target.items()}
    keys = [
        (k, r)
        for k in columns
        for r in dict.fromkeys(["direct", "legacy", k])
        if r in targets
    ]
    arrays = {item: [] for item in keys}
    for w in resample(t.block, n):
        m = w.sum(1)
        k = np.ceil(m / 10).astype(int)
        r = {j: rank_matrix(a, w) * w for j, a in target.items()}
        for method, a in scores.items():
            x = rank_matrix(a, w)
            ix = orders[method]
            top = selected(ix, w, np.minimum(10, m))
            decile = selected(ix, w, k)
            for j in dict.fromkeys(["direct", "legacy", method]):
                if j not in target:
                    continue
                hit = wins[j]
                rho = (x * r[j]).sum(1)
                first = (top @ hit[ix]) / np.minimum(10, m)
                precision = (decile @ hit[ix]) / k
                chance = w @ hit / m
                arrays[method, j].append(
                    np.column_stack([rho, first, precision, precision - chance])
                )
    stacks = {k: np.vstack(v) for k, v in arrays.items()}
    rows = []
    for (method, j), arr in stacks.items():
        labels = wins[j]
        order = orders[method]
        size = int(np.ceil(len(t) / 10))
        row = {
            "method": method,
            "target": j,
            "n": len(t),
            "groups": t.block.nunique(),
            "positives": int(labels.sum()),
            "rate": labels.mean(),
            "top_n": min(10, len(t)),
            "hits": int(labels[order[:10]].sum()),
            "tenth_n": size,
            "tenth_hits": int(labels[order[:size]].sum()),
            "draws": n,
        }
        for i, label in enumerate(["rho", "precision10", "precision", "lift"]):
            x = arr[:, i]
            row[label] = x[0]
            row[label + "_lo"], row[label + "_hi"] = bounds(x)
            base = stacks.get(("direct", j))
            if base is not None:
                delta = x - base[:, i]
                row["delta_" + label] = delta[0]
                row["delta_" + label + "_lo"], row["delta_" + label + "_hi"] = bounds(
                    delta
                )
        rows.append(row)
    return pd.DataFrame(rows)


def by_plate(z, p, cut):
    main = z[z.main.eq(1)].sort_values("key")
    complete = z[z.highest.eq(1)].sort_values("key")
    forward = {
        "direct": "later_direct",
        "legacy": "later_legacy",
        **{k: "later_" + k for k in ALL},
    }
    pred = {k: "first_" + k for k in ALL}
    primary = metrics(main, pred, forward, cut)
    unlimited = (
        primary.copy()
        if main.equals(complete)
        else metrics(complete, pred, forward, cut)
    )
    pair = metrics(p[p.replicated].sort_values("key"), pred, forward, cut)
    summary = pd.concat(
        [
            table.assign(cohort=name)
            for name, table in (
                ("main", primary),
                ("highest", unlimited),
                ("pairs", pair),
            )
        ],
        ignore_index=True,
    )
    t = []
    for k in ALL:
        n = main.sort_values(["first_" + k, "key"], ascending=[False, True]).head(10)
        for rank, r in enumerate(n.to_dict("records"), 1):
            t.append(
                {
                    "method": k,
                    "rank": rank,
                    "prediction": r["first_" + k],
                    "observed": r["later_direct"],
                    "cleared": r["later_direct"] > cut.direct,
                    "in_range": r[DOSE] <= r["peak"],
                    **{
                        name: r[name]
                        for name in [
                            "key",
                            "name",
                            DOSE,
                            "plates",
                            "peak",
                            "growth",
                            "panel",
                            "A549",
                            "anchor",
                            "profile_support",
                        ]
                    },
                }
            )
    return summary, pd.DataFrame(t)


def join_pairs(table, panel):
    halves = {}
    for side in ["high", "low"]:
        a = table[table.side == side].set_index("key")
        if not a.index.is_unique or not len(a):
            raise ValueError("Duplicate or missing level")
        halves[side] = a[CORE[:4]].sort_index()
    u, v = halves.values()
    pd.testing.assert_index_equal(u.index, v.index)
    t = pd.DataFrame(np.minimum(u, v), index=u.index, columns=u.columns).add_prefix(
        "cell_"
    )
    y = panel.merge(t.reset_index(), how="inner", on="key", validate="1:1")
    return y.sort_values("key", ignore_index=True)


def cell(p, cut):
    from repeat_cell import vectors

    raw = vectors()
    _, a = material()
    m = read(OUT / "pairs.csv").dropna().reset_index(drop=True)
    np.testing.assert_array_equal(m.tag, raw.index)
    result = m[["tag", "side", "key", "name", DOSE, "plates"]].join(
        scores(raw.to_numpy(), raw.columns, a)
    )
    y = join_pairs(result, p)
    q = y[y.replicated].reset_index(drop=True)
    cols = {k: "first_" + k for k in CORE[:4]}
    cols.update({"CellGemma " + k: "cell_" + k for k in CORE[:4]})
    row = metrics(q, cols, {"direct": "later_direct"}, cut)
    # Permute at the compound level after pairing the two doses.
    rng = np.random.default_rng(SEED + 1)
    order = np.argsort(rng.uniform(size=(N, len(q))), axis=1)
    response = q.later_direct.rank().to_numpy()
    response = response - response.mean()
    null = response[order] / np.linalg.norm(response)
    for i, rec in row.iterrows():
        x = q[cols[rec.method]].rank().to_numpy()
        x = x - x.mean()
        r = null @ (x / np.linalg.norm(x))
        row.loc[i, "shuffled_ge"] = (1 + np.sum(r >= rec.rho - 1e-12)) / (N + 1)
        row.loc[i, "shuffled_lo"], row.loc[i, "shuffled_hi"] = np.quantile(
            r, [0.025, 0.975]
        )
    return result, row


def load(name):
    return pd.read_csv(
        OUT / (name + ".csv.gz"),
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )


def run(phase, check):
    frozen()
    p = load("exposure")
    cut = read(OUT / "cutoffs.csv").set_index("method").cut
    if phase in ("plates", "all"):
        z = load("levels")
        a, t = by_plate(z, p, cut)
        save("agreement.csv", a, check)
        save("leaders.csv", t, check)
        print(D, len(a), len(t), flush=True)
    if phase in ("cell", "all"):
        v, f = cell(p, cut)
        save("cell_scores.csv", v, check)
        save("cell_agreement.csv", f, check)
        print(D, len(v), len(f), flush=True)
    if phase == "all":
        receipt = {
            "plan": PLAN,
            "scores": {
                str(f.relative_to(OUT)): cd.stamp(f)
                for f in sorted(OUT.iterdir())
                if f.name != "audit.json" and f.is_file()
            },
        }
        save("audit.json", receipt, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--phase", choices=["plates", "cell", "all"], default="all")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
