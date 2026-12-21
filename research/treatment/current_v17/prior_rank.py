"""Freeze rankings across the whole reserved roster and the listed subset."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import prior_search as learn
    from prior_search import HERE, JOBS, D, P, bank, it, save, stamp

require_local(learn, bank, bank.roster, it)
ROUND = HERE.parents[1] / "rounds" / "2026-12-21-prior-use"
OLD = HERE / "ridge" / "scores.csv.gz"
LOCK = P / "lock.json"
REFERENCE = HERE.parents[1] / "rounds" / "2026-12-21-ridge" / "round.json"
N = 5
LAB = "Deposited score"
PAST = "Previous search, filtered"
MEAN = "Equal vote"
PG = it.PG
BASIC = [PG, it.BASE, it.ROUND1, it.FIXED, it.RANDOM, it.LOCAL, it.COV, it.ELITE]
WEIGHTS = BASIC + [f"{PG} {s}" for s in it.m.SEEDS] + ["Round 2", "Round 3"]
RULES = BASIC + [MEAN, LAB] + list(it.FEATURES) + ["Raw " + s for s in bank.data.SINGLE]
LISTS = ["reserved", "product"]
FILES = ["weights.csv", "ranks.csv.gz", "progress.csv", "choices.csv"]
if list(it.FEATURES) != list(bank.features) or len(set(RULES)) != len(RULES):
    raise ValueError("Different feature set")


def meta():
    return {
        "title": "Which five compounds would we pick if medicines had their own slots?",
        "endpoint": json.loads(REFERENCE.read_text())["endpoint"],
        "design": "Retrospective. We reserved every candidate family across all groups and compared five choices per rule. Clinical and historical database matches can include experimental or withdrawn compounds. The smaller product subset and earlier search are reported separately.",
        "source": "research/treatment/current_v17/PRIOR_USE_PLAN.md",
    }


def earlier(t, u):
    s = bank.read(OLD, usecols=["key", "fold", "fraction", "ParticleGAN 0.19.1"])
    a = s[s.fraction.eq(1.0)].set_index("key", verify_integrity=True)
    if (
        set(a.index) != set(t.key)
        or not np.array_equal(a.loc[t.key, "fold"], t.fold)
        or not np.isfinite(a["ParticleGAN 0.19.1"]).all()
    ):
        raise ValueError("Previous search changed")
    return (
        a.groupby("fold")["ParticleGAN 0.19.1"]
        .rank(method="average", pct=True)
        .loc[u.key]
        .to_numpy()
    )


def first(u):
    s = bank.table(bank.K / "first.csv.gz", usecols=["sid", LAB]).set_index(
        "sid", verify_integrity=True
    )
    return bank.data.old.raw_order(s.loc[u.sid, LAB].to_numpy(float))


def score(bankrow, z, b, w, lab):
    if (
        b.key.tolist() != bankrow.key.tolist()
        or not np.isfinite(z).all()
        or z.shape != (len(b), 16)
    ):
        raise ValueError("Wrong reserved inputs")
    scores = {name: z @ w[name] for name in WEIGHTS}
    scores.update({MEAN: z.mean(1), LAB: lab})
    scores.update({name: z[:, i] for i, name in enumerate(it.FEATURES)})
    scores.update({"Raw " + name: b[name].to_numpy(float) for name in bank.data.SINGLE})
    if not set(RULES) <= set(scores):
        raise ValueError("Missing rule")
    return scores


def select(u, job, values):
    rows = []
    for name, x in values.items():
        if x.shape != (len(u),) or not np.isfinite(x).all():
            raise ValueError("Score not finite")
        for roster in LISTS:
            take = u if roster == "reserved" else u.loc[u["product"]]
            if take.empty:
                raise ValueError("Empty list")
            v = take[["key", "sid", "display", "family"]].copy()
            v["score"] = x[take.index]
            v = v.sort_values(["score", "key"], ascending=[False, True])
            v["position"] = np.arange(1, len(v) + 1)
            v["picked"] = v.position.le(N)
            v["job"] = job
            v["method"] = name
            v["roster"] = roster
            v["id"] = "SID " + v.sid.astype(str) + " (" + v.key + ")"
            rows.append(v)
    return pd.concat(rows, ignore_index=True)


def compared(ranks, roster):
    a = ranks[ranks.roster.eq(roster)]
    b = a[a.job.eq("all") & a.method.isin(RULES)]
    sh = a[a.job.eq("shuffled") & a.method.eq(PG)].assign(method=it.SHUFFLE)
    t = pd.concat([b, sh], ignore_index=True)
    if (
        set(t.method) != set(RULES + [it.SHUFFLE])
        or t.duplicated(["method", "key"]).any()
        or t.groupby("method").size().nunique() != 1
    ):
        raise ValueError("Unequal lists")
    return t


def choices(ranks):
    q = compared(ranks, "reserved")
    c = {name: d.id.tolist() for name, d in q[q.picked].groupby("method")}
    if any(len(ids) != N or len(set(ids)) != N for ids in c.values()):
        raise ValueError("Wrong test budget")
    return c


def receipt():
    paths = [
        bank.BANK,
        bank.roster.ROSTER,
        bank.roster.PLAN,
        HERE / "PRIOR_IDENTITY.md",
        OLD,
        REFERENCE,
        HERE / "prior_rank.py",
        HERE / "prior_search.py",
        HERE / "iteration_search.py",
        HERE / "component_search.py",
        HERE / "ridge_rank.py",
        ROUND / "round.json",
        ROUND / "picks.json",
        *map(learn.file, JOBS),
        *(P / v for v in FILES),
    ]
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in paths}


def frozen():
    u, _v, _t = learn.frozen_inputs()
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Changed rankings")
    ranks = bank.read(P / "ranks.csv.gz")
    save(ROUND / "picks.json", choices(ranks), True)
    if set(ranks.key) != set(u.key):
        raise ValueError("Different roster")
    return u, ranks


def run(check):
    u, allowed, t = learn.frozen_inputs()
    lab = first(u)
    prev = earlier(t, u)
    ranks = []
    logs = []
    weights = []
    for job in JOBS:
        inputs, z, b = bank.ranking_rows(t, allowed, job)
        w, log = learn.train_one(job, inputs)
        logs.append(log.assign(job=job))
        for name, vec in w.items():
            if (
                vec.shape != (16,)
                or not np.isfinite(vec).all()
                or vec.min() < 0
                or abs(vec.sum() - 1) > 1e-12
            ):
                raise ValueError("Invalid weight")
            weights.append(
                {"job": job, "method": name, **dict(zip(it.FEATURES, vec, strict=True))}
            )
        values = score(u, z, b, w, lab)
        if job == "all":
            values[PAST] = prev
        ranks.append(select(u, job, values))
    r = pd.concat(ranks, ignore_index=True)
    for name, items in zip(
        FILES,
        [pd.DataFrame(weights), r, pd.concat(logs, ignore_index=True), r[r.picked]],
        strict=True,
    ):
        save(P / name, items, check)
    save(ROUND / "round.json", meta(), check)
    save(ROUND / "picks.json", choices(r), check)
    save(LOCK, receipt(), check)
    frozen()
    print(D, len(u), u["product"].sum(), len(choices(r)), len(r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
