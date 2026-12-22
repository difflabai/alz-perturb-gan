"""Grade frozen lists and keep opportunities, retained choices and clinical evidence separate."""

import argparse
from collections import defaultdict
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_rank as a
    import rank_transfer_eval as e
require_local(a, e)
s = a.s
f = a.f
r = a.r
K = a.K
P = a.P
sb = a.sb
D = a.D
READS = ("updated", "original")
STEPS = tuple(map(str, a.h.STEPS))
AGGREGATES = ("hit", "large", "unknown", "any_flag", "two_trials", "two_large")


def group(row):
    return tuple(row[k] for k in r.KEYS)


def panels(pred, observed):
    data = defaultdict(list)
    for row in pred:
        info = observed[row["parent"]]
        if (row["name"], row["trial"]) != (info["drug"], info["trial"]):
            raise ValueError("Mismatched drug")
        data[group(row)].append(row)
    for rows in data.values():
        if set(e.select(rows, "parent")) != set(observed):
            raise ValueError("Different roster")
        ordered = sorted(rows, key=lambda x: x["parent"])
        for item, (i, cut) in zip(
            rows, r.cut([float(x["score"]) for x in ordered], K), strict=True
        ):
            if item["parent"] != ordered[i]["parent"] or any(
                item[k] != str(v) for k, v in cut.items()
            ):
                raise ValueError("Wrong cutoff")
    for k in sb.CONTROLS:
        if sb.key(k) not in data:
            raise ValueError("Missing control")
    return data


def profiles(linked, reading):
    results = e.endpoints(linked, reading)
    for parent, x in results.items():
        all_rows = [q for q in linked if q["parent"] == parent]
        if len(e.select(all_rows)) != x["studies"]:
            raise ValueError("Duplicate trials")
        positive = [q for q in all_rows if q[reading] == "pass"]
        n = sum(q["larger"] == "yes" for q in positive)
        x.update(
            n_large=n,
            two_trials=int(len(positive) >= 2),
            two_large=int(n >= 2),
            trials_flagged=sum(q["any_flag"] for q in all_rows),
            trials_with_gaps=sum(bool(q["gaps"]) for q in all_rows),
            trials_exit_unknown=sum(q["exit_alert"] == "unknown" for q in all_rows),
            positive_trials="|".join(q["trial"] for q in positive),
            large_trials="|".join(q["trial"] for q in positive if q["larger"] == "yes"),
        )
    return results


def choice_counts(selected, obs):
    if len(selected) != K or len(set(selected)) != K:
        raise ValueError("Wrong budget")
    return {k: sum(obs[x][k] for x in selected) for k in AGGREGATES}


def batch_stats(reading, offers, obs, panels):
    banks = defaultdict(list)
    for offer in offers:
        banks[group(offer)].append(offer)
    for key, lst in banks.items():
        base = panels[key]
        bykey = (key[0], key[1] + "_only", *key[2:])
        decision = panels[bykey]
        groups = [q["parents"].split("|") for q in lst]
        metrics = [choice_counts(items, obs) for items in groups]
        chosen = [i for i, x in enumerate(lst) if x["best_new"] == "True"]
        if (
            len(chosen) != 1
            or len({x["proposal"] for x in lst}) != len(lst)
            or [a["parent"] for a in decision if a["picked"] == "True"]
            != groups[chosen[0]]
        ):
            raise ValueError("Wrong generated choice")
        retained = [i for i, x in enumerate(lst) if x["retained"] == "True"]
        kept = [a["parent"] for a in base if a["picked"] == "True"]
        if retained and (retained != chosen or kept != groups[chosen[0]]):
            raise ValueError("Inconsistent retention")
        used = choice_counts(kept, obs)
        combined = {x for g in groups for x in g}
        names = sorted(obs[p]["drug"] for p in combined if obs[p]["hit"])
        results = dict(
            read=reading,
            **r.group(*key),
            used=len(lst),
            new=bool(retained),
            names="|".join(names),
        )
        for metric in AGGREGATES:
            values = [a[metric] for a in metrics]
            results.update(
                {
                    metric + "_available": sum(obs[p][metric] for p in combined),
                    metric + "_min": min(values),
                    metric + "_max": max(values),
                    metric + "_best_new": values[chosen[0]],
                    metric + "_kept": used[metric],
                }
            )
        yield results


def describe(key, rows, obs, base, read):
    add = choice_counts([a["parent"] for a in rows if a["picked"] == "True"], obs)
    return dict(
        read=read,
        **e.detail(key, rows, obs, base),
        two_trials=add["two_trials"],
        two_large=add["two_large"],
    )


def compare(read, scope, method, data, obs, scores):
    key = scope, method, "both", "1200"
    earlier = sb.key("alz")
    controls = {name: (scope, *sb.key(name)[1:]) for name in sb.CONTROLS}
    # In the input removal check compare against every measured control, plus
    # the full single-column controls on the same roster as an extra hurdle.
    controls = {
        name: k if k in data else ("original", *k[1:]) for name, k in controls.items()
    }
    controls["untrained"] = (*key[:3], "0")
    if earlier in data:
        controls["earlier_release"] = earlier
    meta = dict(read=read, **r.group(*key))
    if key not in data:
        return [], dict(
            **meta,
            status="incomplete",
            controls_beaten="",
            better_untrained="",
            better_earlier="",
            two_seeds_gain="",
            qualifies="",
        )
    checks = []
    better = {}
    for name, ref in controls.items():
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
            if not frac:
                better[name] = test["better"]
    both = all(
        scores[scope, method, str(seed), "1200"]["hit"]
        > scores[scope, "starter", "", ""]["hit"]
        for seed in f.SEEDS
    )
    return checks, dict(
        **meta,
        status="finished",
        controls_beaten=sum(better[k] for k in sb.CONTROLS),
        better_untrained=better["untrained"],
        better_earlier=better.get("earlier_release", ""),
        two_seeds_gain=both,
        qualifies=both and all(better.values()),
    )


def score(read, linked, pred, runs, offers):
    obs = profiles(linked, read)
    data = panels(pred, obs)
    scores = {
        k: describe(k, v, obs, e.weights(data[k[0], "starter", "", ""]), read)
        for k, v in data.items()
    }
    decisions = []
    comparisons = []
    for q in runs:
        if q["scope"] == "synthetic" or q["seed"] != str(f.SEEDS[0]):
            continue
        for suffix in ("", "_only"):
            rows, decision = compare(
                read, q["scope"], q["method"] + suffix, data, obs, scores
            )
            comparisons.extend(rows)
            decisions.append(decision)
    batches = list(batch_stats(read, offers, obs, data))
    return {
        "parents": list(obs.values()),
        "scores": list(scores.values()),
        "comparisons": comparisons,
        "decisions": decisions,
        "batches": batches,
    }


def evaluate(check):
    pred = a.locked()
    linked = e.evidence()
    s.save(r.P / "trials.csv", linked, True)
    runs = s.read(P / "runs.csv")
    offers = s.read(P / "opportunities.csv")
    tables = defaultdict(list)
    for read in READS:
        for k, rows in score(read, linked, pred, runs, offers).items():
            tables[k].extend(rows)
    outcomes = sb.ROUND / "outcomes.csv"
    s.save(
        outcomes,
        [
            {"id": row["parent"], "outcome": row["updated"]}
            for row in linked
            if row["sequence"] == 1
        ],
        check,
    )
    for k, rows in tables.items():
        s.save(P / (k + ".csv"), rows, check)
    audit = {
        "held": D,
        "inputs": {
            k: s.digest(a.HERE / k)
            for k in [
                *e.INPUTS,
                "rank_transfer_eval.py",
                Path(__file__).name,
                "preferences/frozen.json",
                "rank_transfer/trials.csv",
            ]
        },
        "outputs": r.coordinates([P / (k + ".csv") for k in tables] + [outcomes]),
    }
    s.store_json(P / "audit.json", audit, check)
    print(
        D, len(linked), "trials", len(tables["scores"]), "shortlists across two reads"
    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    evaluate(cli.parse_args().check)
