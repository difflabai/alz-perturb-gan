"""Freeze each family-held order, including the training-size and shuffle checks."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import directions_fit as model
    import ridge_rank as rr
    from directions_fit import (
        CONTROL,
        FIRST,
        GAUSS,
        HERE,
        INIT,
        METHODS,
        PG,
        RESAMPLE,
        D,
        P,
        fit,
        it,
        ridge_train,
        save,
        stamp,
    )
    from three_base import table

require_local(model, fit, it, ridge_train, rr)
ROUND = HERE.parents[1] / "rounds/2026-12-21-directions"
# Preserve both the 0.19.0 comparators and the complete 0.19.1 run. Matching
# orders reuse observations and cannot count as independent confirmations.
PREVIOUS = [
    it.ROUND1,
    it.FIXED,
    it.BASE,
    it.RANDOM,
    it.LOCAL,
    it.COV,
    fit.COMPONENT,
    fit.cf.OLD,
    it.SHUFFLE,
    "First logistic",
    "Forest",
    "Joint Full forest",
    "Product Full forest",
    "Minimum Full forest",
    "Stack logistic",
]
CHECKS = [GAUSS, RESAMPLE, INIT, FIRST, CONTROL, rr.ORD, it.PG, *PREVIOUS]
if len(set(CHECKS)) != 22 or PG in CHECKS:
    raise ValueError("Inspect the comparator list")
LOGS = [
    "scores.csv.gz",
    "choices.csv.gz",
    "training.csv.gz",
    "weights.csv.gz",
    "reach.csv.gz",
    "diversity.csv",
]


def label(name, sh):
    if not sh:
        return name
    return CONTROL if name == PG else name + " (shuffled)"


def kept(ids):
    return {s: ids[s] for s in [PG, *CHECKS]}


def shortlist(scores):
    """Keys are sorted before scoring. Avoid matrix-multiply tolerance at ties."""
    if scores.ndim != 2 or len(scores) < 5 or not np.isfinite(scores).all():
        raise ValueError("Expected a complete test matrix")
    return np.argsort(-scores, axis=0, kind="stable")[:5].T


def explore(x, weights, keys):
    if not keys.is_unique or not keys.is_monotonic_increasing or len(keys) != len(x):
        raise ValueError("Unsorted query")
    if weights.shape[1] != x.shape[1] or not len(weights):
        raise ValueError("No complete rules")
    order = shortlist(np.column_stack([x @ w for w in weights]))
    return keys.to_numpy()[order]


def reach(x, keys, proposals, base, top, info):
    a = set(base.ravel())
    b = set(top)
    explored = set()
    counts = {}
    rows = []
    if len(proposals):
        for i, drug in enumerate(explore(x, proposals, keys)):
            group = tuple(sorted(drug))
            counts[group] = counts.get(group, 0) + 1
            explored.update(group)
            rows.append(
                dict(
                    **info,
                    draw=i + 1,
                    **{"choice" + str(j + 1): name for j, name in enumerate(drug)},
                )
            )
    summary = dict(
        **info,
        draws=len(proposals),
        lists=len(counts),
        reached=len(explored),
        outside_start=len(explored - a),
        start=len(a),
        final_outside_start=len(b - a),
        final_unproposed=len(b - explored),
        final_outside_both=len(b - (explored | a)),
    )
    return rows, summary


def same_noise(folder, job):
    trained, init = [it.read(folder / model.file(job, m))["fits"] for m in (PG, INIT)]
    for key in set(trained) & set(init):
        a, b = trained[key], init[key]
        if a["steps"] and b["steps"] and a["steps"][0] != b["steps"][0]:
            raise ValueError("Different initial draws")


def one(job, inputs, held, keys, folder):
    k, f, sh = job
    tag = {"fold": k, "fraction": f, "shuffled": sh}
    predictions = {}
    progress = []
    weights = []
    members = []
    diversity = []
    start, _ = it.mix.starts(it.FEATURES, it.search.GROUPS, [])
    base = explore(held, start, keys)
    same_noise(folder, job)
    for method in METHODS:
        rules, trace, proposals = model.replay(folder, job, inputs, method)
        if (
            len(trace) != 8
            or trace.draws.sum() != len(proposals)
            or len(proposals) > 192
        ):
            raise ValueError("Check proposal budget")
        progress.append(trace.assign(**tag))
        for name, w in rules.items():
            if (
                w.shape != (16,)
                or not np.isfinite(w).all()
                or w.min() < 0
                or abs(w.sum() - 1) > 1e-12
            ):
                raise ValueError("Unexpected averaged weights")
            s = label(name, sh)
            if s in predictions:
                raise ValueError("Duplicate ranking")
            predictions[s] = held @ w
            weights.extend(
                dict(**tag, rule=s, feature=col, weight=value)
                for col, value in zip(it.FEATURES, w, strict=True)
            )
        top = explore(held, rules[method][None, :], keys)[0]
        rows, stats = reach(
            held, keys, proposals, base, top, dict(**tag, method=method)
        )
        members.extend(rows)
        diversity.append(stats)
    return (
        predictions,
        pd.concat(progress, ignore_index=True),
        weights,
        members,
        diversity,
    )


def receipt():
    files = [
        HERE / s
        for s in ["DIRECTIONS_PLAN.md", "directions_fit.py", "directions_rank.py"]
    ] + [rr.P / "lock.json", ROUND / "picks.json", ROUND / "round.json"]
    files += [P / s for s in LOGS]
    draws = sorted((P / "draws").glob("*.json.gz"))
    if len(draws) != 32:
        raise ValueError("Incomplete draws")
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in files + draws}


def verify(t):
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Changed locked order")
    z = table(P / "scores.csv.gz")
    c, ids = fit.old.select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", kept(ids), True)
    return z, c


def run(check):
    source = fit.data.frozen()
    t = source[0]
    z, c = rr.verify(t)
    prev = z.copy()
    progress = []
    weights = []
    members = []
    diversity = []
    for job, inputs, held, te in ridge_train.study_inputs(fit, source):
        k, f, _sh = job
        mask = z.fraction.eq(f) & z.fold.eq(k)
        block = z.loc[mask]
        if not np.array_equal(block.key, t.key.iloc[te]):
            raise ValueError("Held keys changed")
        scores, tr, w, a, b = one(job, inputs, held, block.key, P / "draws")
        for s, v in scores.items():
            if s in prev:
                raise ValueError("Old method overwritten")
            z.loc[mask, s] = v
        progress.append(tr)
        weights.extend(w)
        members.extend(a)
        diversity.extend(b)
        print(D, job, len(scores), len(a), flush=True)
    if not z[prev.columns].equals(prev):
        raise ValueError("Old scores changed")
    for name in [*METHODS, FIRST]:
        if (
            not z[label(name, True)].notna().equals(z.fraction.eq(1))
            or z[name].isna().any()
        ):
            raise ValueError("Incomplete run")
    chosen, ids = fit.old.select(t, z)
    if not chosen[chosen.rule.isin(prev.columns)].reset_index(drop=True).equals(c):
        raise ValueError("Old choices changed")
    meta = {
        "title": "Can four inputs help ParticleGAN choose what to measure?",
        "source": "research/treatment/current_v17/DIRECTIONS_PLAN.md",
        "design": "We proposed combinations in four directions learned inside the training set. Each control had the same budget. Each method chose five compounds in each group of held-out families.",
        "endpoint": fit.old.ENDPOINT + ".",
    }
    for path, rows in zip(
        LOGS,
        [
            z,
            chosen,
            pd.concat(progress, ignore_index=True),
            pd.DataFrame(weights),
            pd.DataFrame(members),
            pd.DataFrame(diversity),
        ],
        strict=True,
    ):
        save(P / path, rows, check)
    save(ROUND / "picks.json", kept(ids), check)
    save(ROUND / "round.json", meta, check)
    save(P / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
