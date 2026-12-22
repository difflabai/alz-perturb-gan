"""Grade the fixed group rules using the previous two assessments."""

import argparse
from collections import defaultdict
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_eval as v
    import preference_group as g
require_local(v, g)
a, e, s, f, r, P, D = v.a, v.e, v.s, v.f, v.r, v.P, v.D


def baselines(scope, method, rule, data):
    ref = {}
    for name in a.sb.CONTROLS:
        key = (scope, *a.sb.key(name)[1:])
        if key not in data:
            key = ("original", *key[1:])
        ref[name] = key
    ref.update(
        winner=(scope, method, "both", "1200"),
        best_generated=(scope, method + "_only", "both", "1200"),
        untrained=(scope, method + "_" + rule, "both", "0"),
        pooled_examples=(scope, "examples_" + rule, "", ""),
    )
    for k in ("local", "random"):
        ref["pooled_" + k] = (scope, k + "_" + rule, "both", "")
    return ref


def compare(read, scope, method, rule, data, obs, scores):
    key = scope, method + "_" + rule, "both", "1200"
    controls = baselines(scope, method, rule, data)
    meta = dict(read=read, **r.group(*key))
    refs = [(n, t) for n, t in controls.items() if t in data]
    if key not in data or len(refs) != len(controls):
        return [], dict(
            **meta,
            status="incomplete",
            controls_beaten="",
            two_seeds_gain="",
            qualifies="",
            fractional_pass="",
        )
    checks = []
    better = defaultdict(list)
    for name, ref in refs:
        for frac in (False, True):
            test = e.compare(
                e.weights(data[key], frac), e.weights(data[ref], frac), obs
            )
            checks.append(
                dict(
                    **meta,
                    reference=name,
                    reference_scope=ref[0],
                    fractional=frac,
                    **test,
                )
            )
            better[frac].append(test["better"])

    def gain(field):
        return all(
            scores[scope, key[1], seed, "1200"][field]
            > scores[scope, "starter", "", ""][field] + 1e-12
            for seed in g.SEEDS
        )

    return checks, dict(
        **meta,
        status="finished",
        controls_beaten=sum(better[False]),
        two_seeds_gain=gain("hit"),
        qualifies=gain("hit") and all(better[False]),
        fractional_pass=gain("fractional_hits") and all(better[True]),
    )


def score(read, linked, pred, groups, runs):
    obs = v.profiles(linked, read)
    data = v.panels([*pred, *groups], obs)
    selected = {g.key(q) for q in groups}
    wanted = selected | {(k[0], "starter", "", "") for k in selected}
    scores = {
        k: v.describe(k, rows, obs, e.weights(data[k[0], "starter", "", ""]), read)
        for k, rows in data.items()
        if k in wanted
    }
    decisions = []
    comparisons = []
    for q in runs:
        if q["scope"] == "synthetic" or q["seed"] != g.SEEDS[0]:
            continue
        for rule in g.OPTIONS:
            rows, decision = compare(
                read, q["scope"], q["method"], rule, data, obs, scores
            )
            decisions.append(decision)
            comparisons.extend(rows)
    return {
        "group_scores": [w for k, w in scores.items() if k in selected],
        "group_comparisons": comparisons,
        "group_decisions": decisions,
    }


def evaluate(check):
    groups = g.locked()
    pred = a.locked()
    linked = e.evidence()
    s.save(r.P / "trials.csv", linked, True)
    runs = s.read(P / "runs.csv")
    tables = defaultdict(list)
    for read in v.READS:
        for k, rows in score(read, linked, pred, groups, runs).items():
            tables[k].extend(rows)
    for k, rows in tables.items():
        s.save(P / (k + ".csv"), rows, check)
    audit = {
        "held": D,
        "inputs": r.coordinates(
            [Path(__file__), g.LOCK, P / "audit.json", Path(v.__file__)]
        ),
        "outputs": r.coordinates([P / (k + ".csv") for k in tables]),
    }
    s.store_json(P / "group_audit.json", audit, check)
    print(
        D,
        len(groups),
        "rankings",
        sum(r["qualifies"] is True for r in tables["group_decisions"]),
        "passes",
        flush=True,
    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    evaluate(cli.parse_args().check)
