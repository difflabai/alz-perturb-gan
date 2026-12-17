"""Freeze predictions for every case without target or external lab scores."""

import argparse

import numpy as np
import pandas as pd

from matches import historic
from selective import (
    FEATURES,
    SEEDS,
    STUDY,
    contrasts,
    digest,
    io,
    local,
    predict,
    rules,
    save,
)

# isort: split
from catalog import inventory, panel, signals
from inputs import relevant


def raw_diff(t, history):
    m = historic() if history else inventory(panel(), False)
    k = relevant(t, [("left", "a"), ("right", "b")])
    v = signals(m, history, k)
    return np.array(
        [v[r.left, r.dose, r.a] - v[r.right, r.dose, r.b] for r in t.itertuples()]
    )


def inputs_for(t):
    q = np.empty((len(t), 16))
    for flag in [False, True]:
        f = t[t.group.eq("History") == flag]
        m = raw_diff(f, flag)
        q[f.index] = contrasts(f, m, flag)
    z = io("pairs")
    prev = io("inputs").loc[z.index[z.fold.eq(-1)], FEATURES[:4]].to_numpy()
    if not np.array_equal(q[t.group.eq("Listed"), :4], np.tanh(10 * prev)):
        raise ValueError("First plate mismatch")
    return q


def lock(check):
    t = local("cases.csv.gz")
    w = rules(check)
    x = inputs_for(t)
    # Compare bytes of the continuous predictions. Rebuild on demand rather
    # than storing a large redundant file. Input order is the fixed tie break.
    q = predict(x, w)
    if len(q) != len(t) or len(q.columns) != 38:
        raise ValueError("Method set changed")
    files = [
        "PLAN.md",
        "selective.py",
        "matches.py",
        "fit.py",
        "lock.py",
        "cases.csv.gz",
        "history_counts.csv",
        "eligibility.csv",
        "rules.csv",
        "../plate_references/lock.json",
        "../plate_references/inputs.py",
        "../plate_references/layout.py",
        "../plate_references/catalog.py",
        "../borrow_cells/features_100.csv.gz",
        "../borrow_cells/history_features.csv",
        "../repurpose/release.py",
        "../repurpose/search.py",
    ]
    for s in SEEDS:
        files.extend(
            [
                f"attempts_{s}.json",
                f"history_{s}.csv",
                f"selected_{s}.csv",
                f"proposals_{s}.csv.gz",
            ]
        )
    files.append("readings.csv.gz")
    save("readings.csv.gz", pd.DataFrame(x[:, :4], columns=FEATURES[:4]), check)
    save(
        "lock.json",
        {
            "study": STUDY,
            "rows": len(t),
            "predictions": hashes(q),
            "columns": list(q),
            "files": {f: digest(f) for f in files},
        },
        check,
    )
    print(STUDY, len(t), "cases", len(q.columns), "methods")


def hashes(q):
    import hashlib

    return {
        c: hashlib.sha256(q[c].to_numpy().astype("<f8").tobytes()).hexdigest()
        for c in q
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    lock(p.parse_args().check)
