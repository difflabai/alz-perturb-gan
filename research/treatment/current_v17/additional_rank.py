"""Predict a preferred side for each randomized comparison, with explicit abstention."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_infer as inf
    import metabolic_rank as previous
    from additional_infer import HERE, D, P, prep, publish, read, stamp
require_local(inf, prep, previous)
MAIN = previous.r.MAIN
TARGET = previous.TARGET
METHODS = TARGET | previous.SIGNAL
FILES = ["scores.csv", "choices.csv", "order.csv"]
LOCK = P / "lock.json"
ROUND = HERE.parents[1] / "rounds" / "2026-12-21-additional-pairs"


def merge(first, second):
    a = first.set_index("parent", verify_integrity=True)
    b = second.set_index("parent", verify_integrity=True)
    if set(a.index) & set(b.index) != {"CHEMBL2048484"}:
        raise ValueError("Lost positive input control")
    # Exact inference tensors are checked separately. Batch dimensions can alter a dot product at machine precision.
    np.testing.assert_allclose(
        a.loc["CHEMBL2048484"].to_numpy(),
        b.loc["CHEMBL2048484"].to_numpy(),
        atol=5e-16,
        rtol=0,
    )
    return pd.concat([a, b.drop(index="CHEMBL2048484")]).reset_index()


def scores():
    t, s, _ = prep.frozen()
    ref, _, _ = previous.frozen()
    fields = ["parent", *previous.SIGNAL]
    old = ref[ref.molecule][fields].astype({k: float for k in fields[1:]})
    new = previous.r.scores(*inf.frozen())[fields]
    z = merge(old, new)
    m = s.merge(z, on="parent", how="left", validate="one_to_one")
    if not m.molecule.eq(m.parent.isin(z.parent)).all() or set(z.parent) - set(
        m.parent
    ) != {"CHEMBL376359"}:
        raise ValueError("Incomplete trial mapping")
    if not np.isfinite(m[m.molecule][list(METHODS)]).all().all():
        raise ValueError("Missing score")
    return t, m


def choose(t, s):
    values = s.set_index("drug", verify_integrity=True)
    rows = []
    for x in t[t.series.isin(["peptide", "pair"])].itertuples():
        a, b = values.loc[x.left], values.loc[x.right]
        pair = x.series == "pair"
        if pair != bool(a.molecule and b.molecule):
            raise ValueError("Wrong intervention type")
        for name, label in (METHODS if pair else TARGET).items():
            v, w = float(a[name]), float(b[name])
            if not np.isfinite([v, w]).all():
                raise ValueError("Missing information")
            pick = x.left if v > w else x.right if v < w else "tie"
            rows.append(
                {
                    "trial": x.trial,
                    "series": x.series,
                    "left": x.left,
                    "right": x.right,
                    "method": name,
                    "label": label,
                    "first": v,
                    "second": w,
                    "preferred": pick,
                    "margin": v - w,
                    "key": x.trial + "-" + pick,
                }
            )
    return pd.DataFrame(rows)


def orders(s):
    subset = s[s.drug.str.endswith("gliflozin")]
    rows = []
    for method, label in METHODS.items():
        q = subset.sort_values([method, "drug"], ascending=[False, True])
        for n, (_, r) in enumerate(q.iterrows(), 1):
            rows.append(
                {
                    "method": method,
                    "label": label,
                    "drug": r.drug,
                    "score": r[method],
                    "rank": n,
                    "best": 1 + int((q[method] > r[method]).sum()),
                    "worst": int((q[method] >= r[method]).sum()),
                }
            )
    return pd.DataFrame(rows)


def registration(c):
    pairs = c[c.series == "pair"]
    picks = {key: g.key.tolist() for key, g in pairs.groupby("label")}
    if any(len(v) != 13 or len(set(v)) != 13 for v in picks.values()) or len(
        picks
    ) != len(METHODS):
        raise ValueError("Wrong comparison budget")
    meta = {
        "title": "Which medicine in each of 13 trials had fewer serious reports?",
        "design": "Development comparison. One decision per trial. Same medicines may recur. A tie uses a slot and stays unresolved. Do not treat slots as independent treatments.",
        "endpoint": "An exact two-sided 95% interval below equal odds for the chosen medicine on “"
        + prep.earlier.LABELS[D][0]
        + "”. Retain all missing or inconclusive outcomes.",
        "source": "research/treatment/current_v17/ADDITIONAL_PLAN.md",
    }
    return picks, meta


def receipt():
    files = [
        P / "predictions.json",
        previous.LOCK,
        HERE / "additional_rank.py",
        ROUND / "round.json",
        ROUND / "picks.json",
        *[P / v for v in FILES],
    ]
    return {str(f.relative_to(HERE.parents[1])): stamp(f) for f in files}


def frozen():
    prep.frozen()
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Changed choices")
    return [read(P / k) for k in FILES]


def run(check):
    t, s = scores()
    c = choose(t, s)
    d = orders(s)
    picks, meta = registration(c)
    for f, rows in zip(FILES, [s, c, d], strict=True):
        publish(P / f, rows, check)
    publish(ROUND / "picks.json", picks, check)
    publish(ROUND / "round.json", meta, check)
    publish(LOCK, receipt(), check)
    frozen()
    print(D, c.loc[c.method == MAIN, ["trial", "preferred"]].to_string(index=False))
    print(d[d.method == MAIN].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
