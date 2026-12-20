"""Score placebo ranks with paired missingness bounds and distinct trial counts."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import multi_rank as plan
from multi_rank import OUT, ROUNDS, publish, read

sys.path.append(str(Path(os.environ["LUNG"]) / "research/treatment/trial_effects"))
from retrieve import OUTCOMES, allocate, average, leave_out, limits

HERE = Path(__file__).resolve().parent
if (
    OUT.parent.resolve() != HERE
    or plan.D
    != json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
):
    raise ImportError("Require local ranking and study")


def cases(t, all_arms):
    yield from leave_out(t)
    yield "not_in_prior_reviews", t[t.prior_files.eq("")]
    yield "new_parents", t[t.new_parent]
    yield from t.groupby("family")
    v = t.copy()
    for n, a in all_arms.groupby("trial"):
        if a.amount_map.eq("ambiguous").all():
            if a.outcome.nunique() != 1:
                raise ValueError("Different results by amount")
            v.loc[v.trial.eq(n), "outcome"] = a.outcome.iloc[0]
    yield "unanimous_unmapped_arms", v
    # After scoring the first protocol dose, show sensitivity to all amounts as a separate diagnostic.
    for scope, first, second in [
        ("any_amount", "pass", "fail"),
        ("every_amount", "fail", "pass"),
    ]:
        v = t.copy()

        def outcome(s, a=first, b=second):
            return a if a in set(s) else b if set(s) == {b} else "unknown"

        v["outcome"] = v.trial.map(all_arms.groupby("trial").outcome.agg(outcome))
        yield scope, v


def combined(ancillary, t):
    if ancillary.trial.duplicated().any() or not t.trial.is_unique:
        raise ValueError("Repeated trial")
    v = t.merge(
        ancillary[["trial", "parent", "outcome", "prior_files"]],
        on=["trial", "parent"],
        validate="1:1",
        how="left",
    )
    if set(v.outcome) - OUTCOMES.keys():
        raise ValueError("Incomplete outcome review")
    return v


def evaluate(t, primary, methods, k, area, label):
    y = t.outcome.map(OUTCOMES).to_numpy()
    hits = np.sum(y == 1)
    fail = np.sum(y == 0)
    missing = np.isnan(y)
    n = len(y)
    header = {
        "panel": area,
        "scope": label,
        "n": n,
        "slots": k,
        "positive": hits,
        "negative": fail,
        "unresolved": int(missing.sum()),
        "target_sets": t.genes.nunique(),
        "different_genes": len(set("|".join(t.genes).split("|")) - {""}),
    }
    if n < k:
        return pd.DataFrame(
            [dict(header, method=key, testable=False) for key in methods]
        ), []
    selections = []
    baseline, weight = allocate(t[primary], t.parent, k)
    count = baseline[y == 1].sum()
    header.update(expected=k * hits / n, expected_upper=k * (n - fail) / n)
    checks = []
    for name in methods:
        hard, w = allocate(t[name], t.parent, k)
        success = hard[y == 1].sum()
        overlap = (hard * baseline).sum()
        low, high = limits(y, baseline, hard)
        tie_low, tie_high = limits(y, weight, w)
        pos = w[y == 1].sum()
        stats = {
            "method": name,
            "testable": True,
            "hits": success,
            "misses": hard[y == 0].sum(),
            "unknown": hard[missing].sum(),
            "tie_hits": pos,
            "tie_unknown": w[missing].sum(),
            "average_precision": average(y, t[name]),
            "gain": count - success,
            "lower_gain": low,
            "upper_gain": high,
            "lower_tie_gain": tie_low,
            "upper_tie_gain": tie_high,
            "overlap": overlap,
            "tail_given_known": float(hypergeom.sf(success - 1, n, hits, k)),
            "tail_if_all_unknown_pass": float(
                hypergeom.sf(success - 1, n, n - fail, k)
            ),
        }
        checks.append(dict(**header, **stats))
        if label == "all":
            for j in range(n):
                x = t.iloc[j]
                selections.append(
                    {
                        "panel": area,
                        "method": name,
                        "trial": x.trial,
                        "parent": x.parent,
                        "name": x["name"],
                        "family": x.family,
                        "genes": x.genes,
                        "score": x[name],
                        "outcome": x.outcome,
                        "selected": hard[j],
                        "tie_weight": w[j],
                        "shared": baseline[j] * hard[j],
                    }
                )
    return pd.DataFrame(checks), selections


def rule(frame, name, small):
    table = frame[frame.scope.eq("all")].set_index("method", verify_integrity=True)
    main = table.loc[name]
    rest = table.drop(name)
    counts = bool(main.positive >= 5 and main.negative >= 5)
    confirm = bool((rest.lower_gain >= 2).all())
    ties = bool((rest.lower_tie_gain > 0).all())
    ap = bool((main.average_precision > rest.average_precision).all())
    direct = ["direct", "gene_direct"] if small else ["direct"]
    omit = frame[frame.scope.str.startswith("omit_") & frame.method.isin(direct)]
    stable = bool(omit.testable.all() and omit.lower_gain.gt(0).all())
    beats = bool(main.hits > main.expected_upper)
    return {
        "primary": name,
        "counts": counts,
        "gain": confirm,
        "ties": ties,
        "precision": ap,
        "omissions": stable,
        "above_random": beats,
        "eligible": bool(counts and confirm and ties and ap and stable and beats),
    }


def repeat(t):
    old = OUT.parents[1] / "trial_effects"
    prior = read(old / "adjudicated.csv").merge(
        read(old / "screen.csv")[["trial", "enrolled"]], on="trial", validate="1:1"
    )
    cols = [
        "trial",
        "parent",
        "name",
        "enrolled",
        "family",
        "outcome",
        "measure",
        "estimate",
        "p",
        "lower95",
        "upper95",
        "record",
    ]
    oldtab = prior[cols].assign(
        sample="earlier", time=prior.visit, amounts=prior.protocol_arm
    )
    fresh = t[~t.status.eq("support")]
    newtab = fresh[cols + ["time", "amounts"]].assign(sample="additional")
    data = pd.concat([oldtab, newtab], ignore_index=True)
    if not data.trial.is_unique:
        raise ValueError("A trial is being counted twice")
    order = data.sort_values(["enrolled", "trial"], ascending=[False, True])
    pairs = []
    for (who, family), tests in order.groupby(["parent", "family"]):
        if len(tests) < 2:
            continue
        large, second = tests.iloc[:2].itertuples()
        match = (
            "unknown"
            if "unknown" in (large.outcome, second.outcome)
            else (
                "different"
                if large.outcome != second.outcome
                else "both " + large.outcome
            )
        )
        pairs.append(
            {
                "parent": who,
                "name": large.name,
                "family": family,
                "studies": len(tests),
                "largest": large.trial,
                "largest_outcome": large.outcome,
                "next": second.trial,
                "next_outcome": second.outcome,
                "result": match,
                "all_passes": tests.outcome.eq("pass").sum(),
                "all_fails": tests.outcome.eq("fail").sum(),
                "unresolved": tests.outcome.eq("unknown").sum(),
            }
        )
    return order, pd.DataFrame(pairs)


def run(check):
    plan.run(True)
    evidence = read(OUT / "trials.csv")
    arms = read(OUT / "all_arms.csv")
    if (
        set(arms.trial) != set(evidence.trial)
        or arms.duplicated(["trial", "active_group"]).any()
    ):
        raise ValueError("Repeated dose or missing study")
    rows = []
    choices = []
    decisions = {}
    for i, (v, methods, k) in enumerate(plan.sets()):
        panel = plan.NAMES[i]
        fixed = combined(evidence[evidence.status.eq("rank")], v)
        primary = "gene_generated" if i else "generated"
        outcomes = pd.DataFrame({"id": fixed.parent, "outcome": fixed.outcome})
        publish(ROUNDS[i] / "outcomes.csv", outcomes, check)
        items = []
        for scope, part in cases(fixed, arms):
            result, detail = evaluate(part, primary, methods, k, panel, scope)
            items.append(result)
            choices.extend(detail)
        frame = pd.concat(items, ignore_index=True)
        decisions[panel] = rule(frame, primary, bool(i))
        rows.append(frame)
    table = pd.concat(rows, ignore_index=True)
    selected = pd.DataFrame(choices)
    for i, methods in enumerate([plan.BASE, plan.BASE | plan.SCORES]):
        lists = json.loads((ROUNDS[i] / "picks.json").read_text())
        which = selected[(selected.panel == plan.NAMES[i]) & selected.selected.eq(1)]
        for name, t in which.groupby("method"):
            if sorted(t.parent) != sorted(lists[methods[name]]):
                raise ValueError("Wrong list")
    all_trials, pairs = repeat(evidence)
    for f, x in [
        ("results.csv", table),
        ("credits.csv", selected),
        ("decision.json", decisions),
        ("repeats.csv", pairs),
        ("combined.csv", all_trials),
    ]:
        publish(OUT / f, x, check)
    print(plan.D, decisions, len(pairs), "pairs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
