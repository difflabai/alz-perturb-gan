"""Freeze every signed search before grading. This file never scores held outcomes."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import iteration_fit as prev
    import iteration_search as it
    import signed_search as sg
    from iteration_fit import cf, data, old
    from three_base import HERE, D, save, stamp, table

require_local(sg, prev, data, old, cf, it)
P = sg.P
ROUND = HERE.parents[1] / "rounds/2026-12-20-signed"
HISTORY = {
    a: "Positive " + a
    for a in [it.PG, it.FIXED, it.ROUND1, it.RANDOM, it.LOCAL, it.COV, it.SHUFFLE]
}
HISTORY[it.PG] = "Positive feedback"
HISTORY[it.ROUND1] = "Positive first round"
REF = [*prev.REFERENCES, prev.COMPONENT, *HISTORY]
FILES = [
    "scores.csv.gz",
    "choices.csv.gz",
    "weights.csv.gz",
    "training.csv",
    "proposals.csv.gz",
]


def checks():
    if (
        json.loads((data.P / "lock.json").read_text()) != cf.receipt()
        or json.loads((prev.P / "lock.json").read_text()) != prev.receipt()
    ):
        raise ValueError("Original model changed")


def receipt():
    files = [
        HERE / p
        for p in [
            "SIGNED_PLAN.md",
            "signed_search.py",
            "signed_fit.py",
            "iteration/lock.json",
            "components/inputs.json",
        ]
    ]
    files.extend(P / name for name in FILES)
    files.extend(sg.archive(*job) for k in range(4) for job in data.jobs(k))
    files.extend([ROUND / "round.json", ROUND / "picks.json"])
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in files}


def frozen():
    checks()
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Different signed choices")
    t, q, x, y, _, _ = prev.frozen()
    z = table(P / "scores.csv.gz")
    c, ids = old.select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", ids, True)
    return t, q, x, y, z, c


def one(t, study, labels, scores, job, refit, check):
    k, f, shuffle = job
    tr, te = study.split(k, f)
    g, fam = study.group[tr], study.family[tr]
    if (
        set(fam) & set(study.family[te])
        or k in g
        or set(study.group[te]) != {k}
        or not all(t.key.iloc[i].is_monotonic_increasing for i in [tr, te])
    ):
        raise ValueError("Invalid family split")
    y = labels[tr]
    if shuffle:
        y = data.scramble(g, y, k)
    x, z, _ = cf.load_scores(k, f, shuffle, tr, te, t)
    print(D, sg.archive(*job).name, flush=True)
    winners, log, records = sg.replay(x, g, fam, y[:, 0], job, refit, check)
    out = {name: z @ u for name, u in winners.items()}
    ref = (
        scores[scores.fraction.eq(f)]
        .reset_index(drop=True)
        .iloc[te]
        .reset_index(drop=True)
    )
    if not np.array_equal(ref.key, t.key.iloc[te]):
        raise ValueError("Misaligned chemical keys")
    if shuffle:
        q = pd.DataFrame({it.SHUFFLE: out[it.PG], HISTORY[it.SHUFFLE]: ref[it.SHUFFLE]})
    else:
        for name in (it.BASE, it.ELITE):
            if not np.array_equal(ref[name], out[name]):
                raise ValueError("Different starting predictions")
        q = ref[old.META + [u for u in REF if u != it.SHUFFLE]].rename(columns=HISTORY)
        q = pd.concat([q, pd.DataFrame(out)], axis=1)
    if (
        q.columns.has_duplicates
        or not np.isfinite(q[old.rules(q)].to_numpy(float)).all()
    ):
        raise ValueError("Invalid held scores")
    weights = pd.DataFrame(
        [
            {"rule": n, "feature": b, "weight": v}
            for n, w in winners.items()
            for b, v in zip(data.FEATURES, w, strict=True)
        ]
    )
    meta = {"fold": k, "fraction": f, "shuffled": shuffle}
    for d in records:
        score = z @ d.pop("vector")
        idx = np.argsort(-score, kind="stable")[: sg.PER]
        for j, i in enumerate(te[idx]):
            d[f"pick{j + 1}"] = int(i)
    return (
        q,
        weights.assign(**meta),
        log.assign(**meta, train=len(tr), passes=y[:, 0].sum(), held=len(te)),
        pd.DataFrame(records).assign(**meta),
    )


def run(check, refit, only):
    checks()
    t, study, _, labels = data.frozen()
    scores = table(prev.P / "scores.csv.gz")
    items = {}
    for k in only or range(4):
        for job in data.jobs(k):
            items[job] = one(t, study, labels, scores, job, refit, check)
    if only:
        return
    frames = []
    for (k, f, sh), (q, *_) in items.items():
        if sh:
            continue
        if f == 1:
            q = pd.concat([q, items[k, f, True][0]], axis=1)
        frames.append(q)
    z = pd.concat(frames, ignore_index=True).sort_values(
        ["fraction", "key"], ignore_index=True
    )
    weights, train, proposals = [
        pd.concat([r[j] for r in items.values()], ignore_index=True) for j in (1, 2, 3)
    ]
    c, ids = old.select(t, z)
    for name, out in zip(FILES, [z, c, weights, train, proposals], strict=True):
        save(P / name, out, check)
    meta = {
        "title": "Allowing negative weights in the search",
        "source": "research/treatment/current_v17/SIGNED_PLAN.md",
        "design": "Retrospective. Five choices per held group of chemical families. Earlier assay results were known.",
        "endpoint": old.ENDPOINT + ". A missing result earns no pass.",
    }
    save(ROUND / "round.json", meta, check)
    save(ROUND / "picks.json", ids, check)
    save(P / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--only", nargs="+", type=int, choices=range(4))
    run(**vars(p.parse_args()))
