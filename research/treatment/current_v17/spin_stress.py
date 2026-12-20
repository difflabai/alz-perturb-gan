"""Post hoc checks on the small OP3 positive control and on dependence between queries."""

import argparse
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

import spin_observe as obs
import spin_score as sc
import spin_screen as ss
import spin_train as st
from spin_screen import D, bs, load, save


def credit(scores, ids):
    m = scores[np.ix_(ids, ids)]
    if m.ndim != 2 or len(m) < 2:
        raise ValueError("Nontrivial square comparison needed")
    diff = np.diag(m)[:, None] - m
    return (
        (diff > sc.EPS).sum(axis=1) + 0.5 * ((abs(diff) <= sc.EPS).sum(axis=1) - 1)
    ) / (len(m) - 1)


def exact(table, scores):
    """Convolve permutation counts for small batches. Weight queries equally across blocks."""
    keep = sc.groups(table, "batch")
    counts = Counter({0: 1})
    true = 0
    size = 0
    scale = int(np.lcm.reduce([2 * (len(j) - 1) for j in keep]))
    for ix in keep:
        n = len(ix)
        if n > 9:
            raise ValueError("Bounded enumeration")
        x = scores[np.ix_(ix, ix)]
        ranks = sc.win_rates(x[:, :, None])[:, :, 0]
        z = np.rint(scale * ranks).astype(int)
        np.testing.assert_allclose(z / scale, ranks, atol=1e-12)
        true += z.trace()
        choices = np.array(list(permutations(range(n))), dtype=int)
        pmf = Counter(z[np.arange(n), choices].sum(axis=1).tolist())
        out = Counter()
        for i, c in counts.items():
            for j, freq in pmf.items():
                out[i + j] += c * freq
        counts = out
        size += n
    total = sum(counts.values())
    tail = sum(v for k, v in counts.items() if k >= true)
    np.testing.assert_allclose(
        sum(k * v for k, v in counts.items()) / (total * size * scale), 0.5
    )
    return size, true / (scale * size), tail, total


def run(cache, folder, check):
    wells, x, columns = obs.measured(folder)
    a = ss.frozen()
    rows = load("by_drug.csv.gz")
    table = rows[
        (rows.cohort == st.COHORT) & (rows.condition == "overlap")
    ].reset_index(drop=True)
    drug = a[a.previous]
    np.testing.assert_array_equal(drug.inchikey, table.inchikey)
    ids = pd.Index(drug.inchikey)
    _ix, t, y = obs.contrast(wells, x, columns, pd.Index(a.inchikey), obs.MAIN)
    np.testing.assert_array_equal(a.inchikey, t.inchikey)
    c = bs.catalog().set_index("inchikey", verify_integrity=True).loc[ids]
    if not c.eligible.all():
        raise ValueError("Ineligible control")
    panel = load("panel.csv")
    measured = st.observed(cache, panel.gene, pd.Index(c.drug))
    ref = st.UNIT(y[drug.index])
    donors = st.UNIT(measured)
    mean = st.UNIT(donors.mean(axis=0))
    score = ref @ mean.T
    index = np.arange(len(table))
    actual = credit(score, index)
    np.testing.assert_allclose(
        table.OP3_expanded.to_numpy(float), actual, rtol=0, atol=1e-12
    )
    size, within, tail, total = exact(table, score)
    families = table.family
    data = []
    for k, v in [
        ("family", families),
        ("batch", table.batch),
        ("drug", table.inchikey),
    ]:
        for item in sorted(v.unique()):
            each = index[v.ne(item)]
            z = credit(score, each)
            data.append(
                {
                    "removed": k,
                    "group": item,
                    "omitted": "|".join(table.drug[v == item]),
                    "retained": len(each),
                    "win": z.mean(),
                    "top": (z == 1).sum(),
                }
            )
    for j in range(len(donors)):
        for name, h in [
            ("only", donors[j]),
            ("without", st.UNIT(np.delete(donors, j, axis=0).mean(axis=0))),
        ]:
            z = credit(ref @ h.T, index)
            data.append(
                {
                    "removed": "donor",
                    "group": name + "_" + str(j + 1),
                    "omitted": "",
                    "retained": len(z),
                    "win": z.mean(),
                    "top": (z == 1).sum(),
                }
            )
    ind = pd.DataFrame(data)
    save("overlap_checks.csv", ind, check)
    trim = ind[ind.removed == "family"]
    group = ind[ind.removed == "batch"]
    # Remove any three drugs, including all possible tie breaks for easy queries.
    triple = [
        credit(score, np.array(js)).mean() for js in combinations(index, len(index) - 3)
    ]
    result = {
        "eligible": size,
        "orders": total,
        "upper": tail,
        "exact_p": tail / total,
        "within": within,
        "win": float(actual.mean()),
        "min_family": float(trim.win.min()),
        "max_family": float(trim.win.max()),
        "min_batch": float(group.win.min()),
        "max_batch": float(group.win.max()),
        "minimum_after_any_three": float(min(triple)),
        "maximum_after_any_three": float(max(triple)),
    }
    save("overlap.json", result, check)
    print(D, "exploratory overlap", result, flush=True)
    # One leave-batch score keeps the frozen rival set. Use all within-batch rows as queries.
    batch = rows[(rows.condition == "batch") & (rows.cohort == st.COHORT)]
    cases = []
    for b, only in batch.groupby("batch"):
        other = batch[batch.batch != b]
        cases.append(
            {
                "batch": b,
                "compounds": len(only),
                "search": only[st.PRIMARY].mean(),
                "retained": len(other),
                "other_batches": other[st.PRIMARY].mean(),
                "best_other": other[list(sc.RIVALS)].mean().max(),
            }
        )
    save("batch_check.csv", pd.DataFrame(cases), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.folder, a.check)
