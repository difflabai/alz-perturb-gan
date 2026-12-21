"""Compare the previously frozen proof set with existing assays and recorded choices."""

import argparse
import gzip
import json

import numpy as np
import pandas as pd

import attainable_verify as checker
from attainable_inputs import FEATURES, HERE, KEYS, LOCK, P, inputs, read, save, stamp

REG = HERE / "iteration/registered.csv"
RESULT = HERE.parents[1] / "rounds/2026-12-20-iteration/outcomes.csv"
PROPOSALS = HERE / "choice/rules.csv.gz"
LISTS = HERE / "choice/selected.csv"
RELEASE = HERE / "ridge/choices.csv.gz"
METHOD = "ParticleGAN 0.19.1"
FILES = [LOCK, HERE / "attainable_eval.py", REG, RESULT, PROPOSALS, LISTS, RELEASE]
OUTPUT = ["joint.csv.gz", "familiar.csv", "summary.csv", "evidence.csv", "audit.csv"]


def panel(u):
    t = read(KEYS)
    t["id"] = "SID " + t.sid.astype(str) + " (" + t.key + ")"
    y = read(RESULT)
    r = read(
        REG,
        usecols=[
            "key",
            "fold",
            "result",
            "testname",
            "parent_name",
            "previous",
            "phase4",
        ],
    )
    g = u.merge(
        t[["key", "fold", "family", "id"]], on=["key", "fold"], validate="1:1"
    ).merge(y, on="id", validate="1:1")
    if (
        len(g) != len(t)
        or len(t) != len(y)
        or not np.array_equal(g.idx, np.arange(len(t)))
        or not set(g.outcome) <= {"pass", "fail", "unknown"}
    ):
        raise ValueError("Misaligned grades")
    g["familiar"] = g.key.isin(r.key)
    g["possible"] = g.status.eq("possible")
    g["basic"] = g.beats.lt(5)
    g["simple"] = g.strict.lt(5)
    g["newly_excluded"] = g.basic & g.status.eq("excluded")
    g["undecided"] = g.status.eq("open")
    p = g.merge(r, on=["key", "fold"], validate="1:1")
    if (
        len(p) != len(r)
        or not p.result.equals(p.outcome)
        or not (p.phase4 | p.previous.ne("")).all()
    ):
        raise ValueError("Prior matches changed")
    return g, r


def earlier(g):
    picks = ["pick" + str(i) for i in range(1, 6)]
    audit = []

    def verify(source, rows):
        ids = rows[picks].to_numpy()
        if (
            ids.min() < 0
            or ids.max() >= len(g)
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        ):
            raise ValueError("Duplicate or unknown pick")
        if not np.all(g.fold.to_numpy()[ids] == rows.fold.to_numpy()[:, None]):
            raise ValueError("Pick in wrong fold")
        matches = np.unique(ids)
        if not g.possible.iloc[matches].all():
            raise ValueError("Excluded choice detected")
        audit.append(
            {
                "source": source,
                "lists": len(rows),
                "unique": len(matches),
                "passes": int(g.outcome.iloc[matches].eq("pass").sum()),
            }
        )
        return matches

    lock = json.loads((HERE / "choice/lock.json").read_text())
    if not all(stamp(p) == lock["choice/" + p.name] for p in [PROPOSALS, LISTS]):
        raise ValueError("Old choices changed")
    rules = read(PROPOSALS)
    if len(rules) != 4096 or len(rules[rules.method.eq("ParticleGAN")]) != 768:
        raise ValueError("Incomplete proposal study")
    proposed = verify("All draws", rules)
    start = verify("Starts", rules[rules.method.eq("Starting winner")])
    gen = verify("Generator", rules[rules.method.eq("ParticleGAN")])
    chosen = read(LISTS)
    # Shuffled inputs produce different ranks, outside this certificate set.
    used = verify("Selected", chosen[chosen.method.ne("Shuffled")])
    final = read(RELEASE)
    final = final[final.fraction.eq(1) & final.rule.eq(METHOD)]
    h = g[g.key.isin(final.key)]
    if (
        len(h) != 20
        or len(final) != 20
        or not h.possible.all()
        or not h.groupby("fold").size().eq(5).all()
    ):
        raise ValueError("Release disagrees with a proof")
    g["seen"] = g.idx.isin(proposed)
    g["selected"] = g.idx.isin(used)
    g["initial"] = g.idx.isin(start)
    g["generator"] = g.idx.isin(gen)
    g["either"] = g.initial | g.generator
    g["final"] = g.key.isin(h.key)
    return pd.DataFrame(audit)


def priority_rows(g, r):
    narrow = g.merge(r, on=["key", "fold"], validate="1:1").drop(columns="result")
    narrow["name"] = narrow.parent_name.where(
        narrow.parent_name.ne(""), narrow.testname
    ).where(narrow.testname.ne("") | narrow.parent_name.ne(""), narrow.previous)
    evidence = []
    for k, o, x, n in inputs():
        proofs = json.loads(gzip.decompress((P / f"proofs-{k}.json.gz").read_bytes()))
        for j in narrow[narrow.fold.eq(k) & narrow.outcome.eq("pass")].itertuples():
            if j.key != o.key.iloc[j.row]:
                raise ValueError("Wrong row")
            proof = proofs[j.key]
            if j.possible:
                weights = proof["weights"]
                for name, w in zip(FEATURES, weights, strict=True):
                    if w:
                        evidence.append(
                            {
                                "name": j.name,
                                "key": j.key,
                                "role": "feature",
                                "group": 0,
                                "term": name,
                                "integer": w,
                                "fraction": w / sum(weights),
                            }
                        )
            elif j.status == "excluded":
                for h, members in enumerate(proof["groups"], 1):
                    den = sum(m[1] for m in members)
                    for i, w in members:
                        evidence.append(
                            {
                                "name": j.name,
                                "key": j.key,
                                "role": "rival",
                                "group": h,
                                "term": o.key.iloc[i],
                                "integer": w,
                                "fraction": w / den,
                            }
                        )
    return narrow, pd.DataFrame(evidence)


def summarize(g):
    stats = []
    cols = [
        "simple",
        "basic",
        "possible",
        "undecided",
        "newly_excluded",
        "tied_cut",
        "seen",
        "initial",
        "generator",
        "either",
        "final",
    ]
    for name, u in [("all", g), ("familiar", g[g.familiar])]:
        for f in [-1, 0, 1, 2, 3]:
            v = u if f == -1 else u[u.fold.eq(f)]
            for status in ["any", "pass", "fail", "unknown"]:
                r = v if status == "any" else v[v.outcome.eq(status)]
                stats.append(
                    dict(
                        panel=name,
                        fold=f,
                        outcome=status,
                        n=len(r),
                        **{col: int(r[col].sum()) for col in cols},
                    )
                )
    return pd.DataFrame(stats)


def evaluate(check):
    g, r = panel(checker.run())
    audit = earlier(g)
    narrow, evidence = priority_rows(g, r)
    m = summarize(g)
    for n, t in zip(OUTPUT, [g, narrow, m, evidence, audit], strict=True):
        save(P / n, t, check)
    save(
        P / "evaluation.json",
        {
            str(p.relative_to(HERE.parents[1])): stamp(p)
            for p in [*FILES, *[P / k for k in OUTPUT]]
        },
        check,
    )
    print(m[m.fold.eq(-1)].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    evaluate(cli.parse_args().check)
