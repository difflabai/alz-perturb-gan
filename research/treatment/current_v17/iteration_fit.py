"""Freeze all policies and held picks without grading them."""

import argparse
import json

import numpy as np
import pandas as pd

import three_base
from iteration_scope import local_imports, require_local
from three_base import HERE, D, save, stamp, table

with local_imports():
    import component_data as data
with local_imports():
    import component_fit as cf
    from component_fit import old
import iteration_search as it

require_local(three_base, data, cf, old, old.r, it)
if data.LATER != old.r.ids.AIDS[D][1:]:
    raise ValueError("Wrong outcome panel")

P = HERE / "iteration"
ROUND = HERE.parents[1] / "rounds/2026-12-20-iteration"
COMPONENT = "Previous component search"
REFERENCES = data.SINGLE + [
    data.CLEAR,
    "Equal vote",
    "Stack logistic",
    "Stack ridge",
    "Stack forest",
    cf.OLD,
    *cf.REFERENCE,
]


def file(k, f, shuffle):
    return (
        P / "draws" / f"{k}-{round(f * 100)}-{'shuffled' if shuffle else 'fit'}.json.gz"
    )


def original(k, f, ref, audit, held):
    for rule in [it.BASE, it.ELITE]:
        if not np.array_equal(ref[rule].to_numpy(), held[rule]):
            raise ValueError("Different starting predictions")
    if f == 1:
        prev = it.read(data.P / "fits" / f"{k}-100-Centered.json.gz")
        if (
            not np.array_equal(
                ref["Centered / ParticleGAN"].to_numpy(), held[it.ROUND1]
            )
            or not np.array_equal(prev["elite"], audit["elite"])
            or not np.array_equal(prev["score"], audit["score"])
            or prev["runs"] != [audit["runs"][f"{seed}-{it.PG}"] for seed in it.m.SEEDS]
        ):
            raise ValueError("Different first round")


def one(t, study, labels, previous, k, f, shuffle, refit, check):
    tr, te = study.split(k, f)
    g, fam = study.group[tr], study.family[tr]
    if (
        set(fam) & set(study.family[te])
        or k in g
        or set(study.group[te]) != {k}
        or not all(t.key.iloc[i].is_monotonic_increasing for i in [tr, te])
    ):
        raise ValueError("Broken split")
    v = labels[tr]
    if shuffle:
        v = data.scramble(g, v, k)
    x, z, _ = cf.load_scores(k, f, shuffle, tr, te, t)
    dest = file(k, f, shuffle)
    print(D, dest.name, flush=True)
    winners, audit, log = it.run(x, g, fam, v[:, 0], dest, refit, check)
    held = {name: z @ u for name, u in winners.items()}
    if shuffle:
        row = pd.DataFrame({it.SHUFFLE: held[it.PG]})
    else:
        ref = (
            previous[previous.fraction.eq(f)]
            .reset_index(drop=True)
            .iloc[te]
            .reset_index(drop=True)
        )
        if not np.array_equal(ref.key, t.key.iloc[te]):
            raise ValueError("Misaligned keys")
        original(k, f, ref, audit, held)
        row = ref[old.META + REFERENCES + [it.PG]].rename(columns={it.PG: COMPONENT})
        row = pd.concat([row, pd.DataFrame(held)], axis=1)
    if (
        row.columns.has_duplicates
        or not np.isfinite(row[old.rules(row)].to_numpy(float)).all()
    ):
        raise ValueError("Invalid score")
    weights = pd.DataFrame(
        [
            {"rule": name, "feature": key, "weight": value}
            for name, w in winners.items()
            for key, value in zip(data.FEATURES, w, strict=True)
        ]
    )
    info = {"fold": k, "fraction": f, "shuffled": shuffle}
    return (
        row,
        log.assign(**info, train=len(v), passes=v[:, 0].sum(), held=len(te)),
        weights.assign(**info),
    )


def receipt():
    sources = [
        HERE / k
        for k in [
            "iteration_scope.py",
            "iteration_search.py",
            "iteration_fit.py",
            "ITERATION_PLAN.md",
        ]
    ]
    sources += [data.P / k for k in ["lock.json", "inputs.json"]] + [
        P / k
        for k in ["scores.csv.gz", "training.csv", "weights.csv.gz", "choices.csv.gz"]
    ]
    want = {file(*job).name for k in range(4) for job in data.jobs(k)}
    paths = sorted((P / "draws").glob("*.json.gz"))
    if {p.name for p in paths} != want:
        raise ValueError("Incomplete proposal archive")
    return {str(p.relative_to(HERE)): stamp(p) for p in sources + paths}


def frozen():
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Check iteration lock")
    t, q, x, y, _, _ = cf.frozen()
    z = table(P / "scores.csv.gz")
    c, ids = old.select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", ids, True)
    return t, q, x, y, z, c


def run(only, fraction, refit, check):
    t, study, _, labels = data.frozen()
    if json.loads((data.P / "lock.json").read_text()) != cf.receipt():
        raise ValueError("Changed component model")
    prev = table(data.P / "scores.csv.gz")
    results = {}
    for k in only or range(4):
        for job in data.jobs(k):
            if not fraction or job[1] in fraction:
                results[job] = one(t, study, labels, prev, *job, refit, check)
    if only or fraction:
        return
    frames = []
    for (k, f, sh), (row, _, _) in results.items():
        if sh:
            continue
        if f == 1:
            row = pd.concat([row, results[k, f, True][0]], axis=1)
        frames.append(row)
    scores = pd.concat(frames, ignore_index=True).sort_values(
        ["fraction", "key"], ignore_index=True
    )
    log, weights = [
        pd.concat([r[idx] for r in results.values()], ignore_index=True)
        for idx in (1, 2)
    ]
    choices, ids = old.select(t, scores)
    meta = {
        "title": "Learning from the strongest proposals",
        "source": "research/treatment/current_v17/ITERATION_PLAN.md",
        "design": "Known results. Five picks in each of four groups of held chemical families.",
        "endpoint": old.ENDPOINT + ". A missing result does not count as a pass.",
    }
    for path, value in [
        (P / "scores.csv.gz", scores),
        (P / "training.csv", log),
        (P / "weights.csv.gz", weights),
        (P / "choices.csv.gz", choices),
        (ROUND / "round.json", meta),
        (ROUND / "picks.json", ids),
    ]:
        save(path, value, check)
    save(P / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--fraction", type=float, nargs="+", choices=data.FRAC)
    run(**vars(p.parse_args()))
