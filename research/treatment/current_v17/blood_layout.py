"""How much of the signal might follow libraries, positions or noisy controls?"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import blood_axes as ba
import blood_bridge as br
import blood_choose as ch
import blood_evaluate as be
import blood_lab as bl
import blood_second as bs
import blood_second_eval as audit
import blood_vehicle as bv

SHARE = 0.80


def layout():
    w = bv.read("blood_wells.csv.gz")
    w["block"] = w.groupby("unit").plate.rank(method="dense").astype(int)
    w["row"] = w.well.str[0]
    w["column"] = w.well.str[1:].astype(int)
    w["fraction"] = w.myeloid / w.total
    q = w[w.kind == "test"]
    if (q.groupby("drug")[["block", "well"]].nunique() != 1).any().any():
        raise ValueError("Layout changed")
    if not w.groupby("batch").well.apply(lambda v: v.str[0].nunique()).eq(1).all():
        raise ValueError("Library covers multiple rows")
    return w


def solvent(w):
    records = []
    for (name, block, unit), s in w[w.kind != "test"].groupby(
        ["drug", "block", "unit"]
    ):
        if len(s) != 8 or s.plate.nunique() != 1 or not s.row.is_unique:
            raise ValueError("Incomplete control rows")
        use = s[s.myeloid >= 20]
        info = {"material": name, "block": block, "unit": unit}
        for a, b in itertools.permutations(use.itertuples(), 2):
            records.append(
                dict(
                    **info,
                    comparison="pair",
                    row=a.row,
                    other=b.row,
                    relative=a.fraction / b.fraction,
                )
            )
        for a in use.itertuples():
            other = use[use.row != a.row]
            records.append(
                dict(
                    **info,
                    comparison="pool",
                    row=a.row,
                    other="others",
                    relative=a.fraction / (other.myeloid.sum() / other.total.sum()),
                )
            )
    pairs = pd.DataFrame(records)
    pairs["enough"] = pairs.relative.ge(SHARE)
    results = []
    for (material, kind), q in pairs.groupby(["material", "comparison"]):
        t = q.pivot(
            index=["block", "row", "other"], columns="unit", values="enough"
        ).dropna()
        if t.shape[1] != 3:
            raise ValueError("Missing donor")
        separate = t.groupby(level="block").mean().prod(axis=1)
        results.append(
            {
                "material": material,
                "comparison": kind,
                "within": len(q),
                "one_pass": q.enough.sum(),
                "one_rate": q.enough.mean(),
                "positions": len(t),
                "pass_three": t.all(axis=1).sum(),
                "three_rate": t.all(axis=1).mean(),
                "independent_expected": separate.mean(),
            }
        )
    return pairs, pd.DataFrame(results)


def all_controls(w, folder, axis, cutoff, main):
    with np.load(folder / "measured.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], w.id)
        ix = pd.Index(data["genes"]).str.upper().get_indexer(axis.index)
        if (ix < 0).any():
            raise ValueError("Missing gene")
        x = data["values"][list(bv.GROUPS).index("myeloid")]
        valid = x.sum(1) > 0
        z = np.zeros((len(w), len(ix)))
        z[valid] = ch.log_cpm(x[valid])[:, ix]
    eligible = set(main.loc[main.enough, "drug"])
    out = []
    for plate, s in w.groupby("plate"):
        ctl = s[s.kind == "vehicle"]
        a = s[s.drug.isin(eligible)]
        if len(ctl) != 8 or ctl.myeloid.min() < 20 or a.myeloid.min() < 20:
            raise ValueError("Wrong controls")
        a = a.copy()
        a["pool_share"] = a.fraction / (ctl.myeloid.sum() / ctl.total.sum())
        a["pooled"] = ch.opposition(
            z[a.index] - ch.log_cpm(x[ctl.index].sum(0, keepdims=True))[:, ix], axis
        )
        for b in ctl.itertuples():
            score = ch.opposition(z[a.index] - z[b.Index], axis)
            ratio = a.fraction / b.fraction
            out.append(
                a[
                    [
                        "plate",
                        "unit",
                        "drug",
                        "row",
                        "column",
                        "block",
                        "pool_share",
                        "pooled",
                    ]
                ].assign(
                    control=b.row,
                    paired=a.row.eq(b.row),
                    relative=ratio,
                    score=score,
                    above=score > cutoff,
                    shared=ratio >= SHARE,
                    passes=(score > cutoff) & (ratio >= SHARE) & a.pooled.gt(0),
                )
            )
    comparisons = pd.concat(out, ignore_index=True)
    groups = comparisons.groupby(["drug", "unit"])
    if not groups.size().eq(8).all() or not groups.paired.sum().eq(1).all():
        raise ValueError("Unbalanced controls")
    summary = groups.agg(
        above=("above", "sum"),
        shared=("shared", "sum"),
        passes=("passes", "sum"),
        pooled=("pooled", "first"),
        pool_share=("pool_share", "first"),
    )
    minimum = (
        summary.groupby(level="drug")
        .min()
        .rename(
            columns={
                "above": "min_above",
                "passes": "min_all",
                "shared": "min_share",
                "pooled": "min_pooled",
                "pool_share": "min_pooled_share",
            }
        )
    )
    joined = (
        main[main.enough]
        .reset_index()
        .set_index("drug", verify_integrity=True)
        .join(minimum)
    )
    np.testing.assert_allclose(joined.min_pooled, joined.plate_minimum, atol=2e-14)
    paired = comparisons[comparisons.paired].groupby("drug")
    np.testing.assert_array_equal(paired.passes.all().loc[joined.index], joined.passes)
    np.testing.assert_allclose(
        paired.relative.min().loc[joined.index], joined.share_minimum
    )
    selected = [
        "inchikey",
        "repeats",
        "plate_repeats",
        "passes",
        "share_minimum",
        *minimum.columns,
    ]
    table = joined[selected].copy()
    table["paired_share"] = table.share_minimum.ge(SHARE)
    table["pooled_share"] = table.min_pooled_share.ge(SHARE)
    table["pooled_gate"] = table.plate_repeats & table.pooled_share
    for n in [4, 6, 8]:
        table[f"all_{n}"] = table.min_all.ge(n)
    return comparisons, table.reset_index()


def ceiling(table):
    stats = []
    for (n, scope), s in table.groupby(["train", "scope"]):
        if s.available.nunique() != 1 or s.positive_pool.nunique() != 1:
            raise ValueError("Different universes")
        size = int(s.available.iloc[0])
        yes = int(s.positive_pool.iloc[0])
        top = min(yes, ch.N)
        tails = hypergeom.sf(np.arange(top + 1) - 1, size, yes, ch.N)
        safe = np.flatnonzero(tails <= 0.05)
        for k in ["original"] if scope == "all" else ["paired", "search"]:
            baselines = (
                [m for m in ch.MAIN if m != ch.METHOD]
                if k == "original"
                else [m for m in br.SIMPLE if m != br.MIX]
                if k == "paired"
                else audit.SEARCH_BASELINES
            )
            rows = s[s.method.isin(baselines)]
            if len(rows) != len(baselines):
                raise ValueError("Missing competitor")
            best = rows.hits.max()
            stats.append(
                {
                    "train": n,
                    "scope": scope,
                    "question": k,
                    "available": size,
                    "positives": yes,
                    "maximum": top,
                    "strongest": best,
                    "ceiling_margin": top - best,
                    "best_tail": tails[-1],
                    "first_p05": safe[0] if len(safe) else None,
                    "minimum_needed": max(best + 2, safe[0]) if len(safe) else None,
                    "possible": top >= best + 2 and tails[-1] <= 0.05,
                }
            )
    return pd.DataFrame(stats)


def localized(x, pred, groups):
    true = ba.unit(x) @ ba.unit(pred).T
    same = np.diag(true)[:, None]
    credit = (true < same).astype(float) + 0.5 * (true == same)
    for kind, m in groups.items():
        m = m & ~np.eye(len(x), dtype=bool)
        rivals = m.sum(1)
        use = rivals > 0
        if not use.any():
            raise ValueError("No comparison")
        win = (credit * m).sum(1)[use] / rivals[use]
        yield {
            "competitors": kind,
            "queries": use.sum(),
            "median": float(np.median(rivals[use])),
            "mean": win.mean(),
            "cosine": np.diag(true)[use].mean(),
        }


def address(folder, w, axes, c, values):
    t, x, pool = next(
        (t, x, p)
        for panel, t, x, p in bl.profiles(folder, axes.index)
        if panel == bl.MAIN
    )
    s = c[c.eligible].copy()
    p = w[w.kind == "test"].drop_duplicates("drug").set_index("drug").loc[s.drug]
    fam = bs.load("cohort.csv").set_index("inchikey").loc[s.inchikey].family

    def same(v):
        a = v.to_numpy()
        return a[:, None] == a[None, :]

    block = same(p.block)
    row = block & same(p.row)
    groups = {
        "everyone": np.ones_like(row),
        "block": block,
        "row": row,
        "column": block & same(p.column),
        "different_family": block & ~same(fam),
    }
    others = row & ~np.eye(len(p), dtype=bool)
    if not others.any(1).all():
        raise ValueError("Empty other drugs")
    obs = {}
    for unit, g in t[t.kind == "test"].groupby("unit"):
        idx = (
            g.reset_index()
            .set_index("drug", verify_integrity=True)
            .loc[s.drug, "index"]
        )
        pos = x[idx.to_numpy()]
        obs[unit] = {
            "paired": pos,
            "pooled": pool[idx.to_numpy()],
            "center_row": pos - (others / others.sum(1)[:, None]) @ pos,
        }
    scores = []
    for unit, items in obs.items():
        for control, actual in items.items():
            predictions = {
                be.READ: np.mean(
                    [a[control] for who, a in obs.items() if who != unit], axis=0
                )
            }
            if control != "pooled":
                predictions.update({k: v[s.index] - v[-1] for k, v in values.items()})
            for k, y in predictions.items():
                for q in localized(actual, y, groups):
                    scores.append(dict(unit=unit, control=control, starter=k, **q))
    return pd.DataFrame(scores)


def run(folder, check=False, control_only=False):
    w = layout()
    pairs, summary = solvent(w)
    bs.save("control_shares.csv.gz", pairs, check)
    bs.save("control_summary.csv", summary, check)
    if control_only:
        print(summary.to_string(index=False))
        return
    axes, c, values, _, cutoff = ch.frozen()
    br.frozen()
    main = audit.universe()[bl.MAIN]
    detail, robust = all_controls(w, folder, axes[ch.REF], cutoff, main)
    exact = ceiling(bs.load("totals.csv"))
    result = address(folder, w, axes, c, values)
    for name, t in [
        ("solvents.csv.gz", detail),
        ("stability.csv", robust),
        ("attainable.csv", exact),
        ("layout.csv", result),
    ]:
        bs.save(name, t, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check, a.controls)
