"""Does the number of correct dose labels exceed what relabeling would produce?"""

import argparse
import itertools as it

import numpy as np
import pandas as pd

from drugs import HERE, compute, report


def assignments(mats, prefix="saracatinib@"):
    keys = sorted(next(iter(mats.values())))
    doses = np.array([i for i, k in enumerate(keys) if k.startswith(prefix)])
    assert len(doses) == 3 and len(mats) == 3
    x = np.asarray([[draw[k] for k in keys] for draw in mats.values()], dtype=float)
    x -= x.mean(axis=1, keepdims=True)
    n = len(keys)
    a = x.reshape(3 * n, -1)
    gram = a @ a.T
    values = []
    # Reassign the three dose labels jointly within each of the other seeds.
    # Fixing the first seed removes an arbitrary common relabeling.
    for p, q in it.product(it.permutations(doses), repeat=2):
        idx = np.arange(3 * n).reshape(3, n)
        idx[1, doses] = n + np.asarray(p)
        idx[2, doses] = 2 * n + np.asarray(q)
        hits = 0
        for i in range(3):
            held = idx[i, doses]
            b, c = idx[(i + 1) % 3], idx[(i + 2) % 3]
            # Correlations with the normalized sum are unchanged by dividing by two.
            num = gram[np.ix_(held, b)] + gram[np.ix_(held, c)]
            den = np.sqrt(gram[held, held, None]) * np.sqrt(
                gram[b, b] + gram[c, c] + 2 * gram[b, c]
            )
            score = num / den
            best = score.max(axis=1)
            hits += np.sum(
                (score[np.arange(len(doses)), doses] == best)
                & ((score == best[:, None]).sum(1) == 1)
            )
        values.append(hits)
    return values


def run():
    rows = []
    dist = []
    for cap, tag in [(320, ""), (8192, "long_")]:
        data = compute(cap, return_matrices=True)
        d = pd.read_csv(HERE / (tag + "retrieval.csv"))
        target = d[d.exposure.str.startswith("saracatinib@")]
        s = pd.read_csv(HERE / (tag + "drug_scores.csv"))
        active = s[~s.exposure.isin(["blank1", "blank2"])]
        freq = np.ones(1, dtype=int)
        successes = 0
        for key, mats in data.items():
            hits = assignments(mats)
            assert hits[0] == int(target[target.profile.eq(key)].correct.sum())
            successes += hits[0]
            freq = np.convolve(freq, np.bincount(hits, minlength=10))
        assert int(freq.sum()) == 36**3
        rows.append(
            {
                "cap": cap,
                "active": len(d),
                "same_molecule": d.same_molecule.sum(),
                "same_exposure": d.correct.sum(),
                "median_distinct": active["unique"].median(),
                "all_capped": s.capped.sum(),
                "doses": len(target),
                "same_drug": target.same_molecule.sum(),
                "correct_dose": successes,
                "assignments": freq.sum(),
                "as_good": freq[successes:].sum(),
                "fraction": freq[successes:].sum() / freq.sum(),
            }
        )
        dist.extend(
            {"cap": cap, "correct_dose": n, "allocations": value}
            for n, value in enumerate(freq)
        )
    return {"dose": pd.DataFrame(rows), "dose_distribution": pd.DataFrame(dist)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    result = run()
    print(result["dose"].to_string(index=False))
    report(result, p.parse_args().write)
