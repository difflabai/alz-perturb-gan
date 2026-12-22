"""Score frozen preferences against trial outcomes. Preserve the original and updated reads."""

import argparse
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_data as exits
    import rank_transfer_rank as ranks
require_local(ranks, exits)
src = ranks.src
sb = ranks.scoreboard
P = src.OUTPUT
D = src.HELD
HERE = src.HERE
F = src.FEATURES
K = src.SLOTS[D]
EXTRA = P / "additional_sources.csv"
READS = ("original", "updated")
EXPECT = {
    "copd": (25, 64, 1, 16, 14, 3, 14),
    "osteo": (4, 6, 2, 1, 2, 2, 1),
    "alz": (39, 53, 2, 14, 11, 2, 12),
}[D]
INPUTS = [
    "everyday/results.csv",
    "full_decoder/graded.csv.gz",
    "recovery/pairs.csv",
    "recovery/trials.csv",
    "completion/review_queue.csv",
    "completion_data.py",
    "RANK_TRANSFER_EVIDENCE.md",
    "rank_transfer/additional_sources.csv",
    "rank_transfer/frozen.json",
]
CONTROLS = [*sb.CONTROLS, *F]
STRICT = [x for x in CONTROLS if x not in {"mean_elite", "difference"}]


def select(rows, key="trial"):
    data = {x[key]: x for x in rows}
    if len(data) != len(rows):
        raise ValueError("Duplicate " + key)
    return data


def join(a, b, keys):
    for k in keys:
        if a[k] != b[k]:
            raise ValueError("Wrong " + k + " in " + a.get("trial", ""))


def reviewed(r, extra):
    """Only an explicit test on the original contrast can resolve an unknown."""
    if extra is None:
        return r["outcome"]
    join(
        r, extra, ["trial", "drug", "active_id", "control_id", "active_n", "control_n"]
    )
    if (
        r["result_type"] != "SECONDARY"
        or r["outcome"] != "unknown"
        or not extra["source"].startswith("https://")
        or not extra["location"]
        or not extra["reason"]
    ):
        raise ValueError("Unexpected source")
    for k in ["active_value", "control_value"]:
        if not math.isclose(float(r[k]), float(extra[k]), rel_tol=1e-12):
            raise ValueError("Wrong visit or arm")
    op = extra["operator"]
    if op not in {"=", "<", ""}:
        raise ValueError("Check analysis")
    if not op:
        if extra["p"] or extra["revised"] != "unknown":
            raise ValueError("Need a test")
        return "unknown"
    p = float(extra["p"])
    if not 0 <= p <= 1 or op == "<" and p > 0.05:
        raise ValueError("Test does not resolve threshold")
    # SGRQ scores decrease with improvement. DAD scores increase.
    favorable = float(r["arm_difference"]) * {"copd": -1, "alz": 1}[D] > 0
    label = "pass" if favorable and (p < 0.05 or p == 0.05 and op == "<") else "fail"
    if label != extra["revised"]:
        raise ValueError("Direction or test mismatch")
    return label


def harm(r, a):
    join(r, a, ["trial", "drug"])
    flag = r["safety_review"]
    if (flag or "none recorded") != a["earlier_flag"]:
        raise ValueError("Old flag changed")
    alert = "unknown"
    if a["ae_per_100"]:
        observed = exits.interval(
            *(
                int(a[k])
                for k in (
                    "ae_active",
                    "ae_control",
                    "started_active",
                    "started_control",
                )
            )
        )
        if any(
            abs(v - float(a[k])) > 1e-9
            for v, k in zip(
                observed, ("ae_per_100", "ae_lower", "ae_upper"), strict=True
            )
        ):
            raise ValueError("Check departures")
        alert = "yes" if observed[0] >= 2 else "no"
    if a["new_alert"] != ("no" if alert == "yes" and flag else alert):
        raise ValueError("Exit warning changed")
    return dict(
        earlier_flag=flag,
        gaps=a["earlier_gaps"],
        concern=a["concern"],
        exit_alert=alert,
        any_flag=bool(flag) or alert == "yes",
        **{
            k: a[k]
            for k in (
                "deaths_per_100",
                "serious_per_100",
                "ae_active",
                "started_active",
                "ae_control",
                "started_control",
                "ae_per_100",
                "ae_lower",
                "ae_upper",
                "exit_check",
                "missing",
                "period",
                "safety_period",
            )
        },
    )


def evidence():
    t, _ = src.locked()
    roster = select([a for a in t if a["disease"] == D], "parent")
    daily = select(
        [
            a
            for a in src.parse(gzip.decompress((HERE / INPUTS[1]).read_bytes()))
            if a["panel"] == "daily" and a["method"] == "decoded_generated"
        ]
    )
    studies = select(src.read(HERE / INPUTS[0]))
    pairs = select([a for a in src.read(HERE / INPUTS[2]) if a["trial"] in daily])
    prior = select(src.read(HERE / INPUTS[3]))
    safety = select(src.read(HERE / INPUTS[4]))
    extra = select(src.read(EXTRA))
    if set(pairs) != set(daily) or set(daily) != {r["trial"] for r in roster.values()}:
        raise ValueError("Incomplete roster")
    linked = []
    for parent, drug in roster.items():
        key = drug["trial"]
        q = daily[key]
        pp = pairs[key]
        group = sorted(
            [a for a in studies.values() if a["parent"] == parent],
            key=lambda a: (-int(a["enrolled"]), a["trial"]),
        )
        second = group[1]["trial"] if len(group) > 1 else ""
        if (group[0]["trial"], len(group), second) != (
            key,
            int(pp["studies"]),
            pp["second_trial"],
        ):
            raise ValueError("Trial order changed")
        join(q, group[0], ["trial", "parent", "drug", "outcome", "larger"])
        join(q, prior[key], ["safety_review"])
        if (
            q["drug"] != drug["name"]
            or pp["reported"] != q["outcome"]
            or second
            and pp["repeat"] != prior[second]["outcome"]
        ):
            raise ValueError("Wrong status")
        for i, r in enumerate(group):
            n = r["trial"]
            row = prior[n]
            join(row, r, ["parent", "drug", "outcome", "larger", "trial"])
            if (r["selected"] == "True") != (i == 0):
                raise ValueError("Wrong main trial")
            check = extra.get(n)
            new = reviewed(r, check)
            linked.append(
                dict(
                    parent=parent,
                    name=drug["name"],
                    family=drug["family"],
                    trial=n,
                    sequence=i + 1,
                    enrolled=r["enrolled"],
                    original=r["outcome"],
                    updated=new,
                    larger=r["larger"],
                    **harm(row, safety[n]),
                    active=r["active"],
                    control=r["control"],
                    visit=r["reported"],
                    measure=r["measure"],
                    analysis=r["result_type"],
                    study=r["registry"],
                    review=(check or {}).get("source", ""),
                )
            )
    if not set(extra) <= {p["trial"] for p in linked}:
        raise ValueError("Unmatched new study")
    main = [r for r in linked if r["sequence"] == 1]
    counts = [Counter(r[h] for r in main) for h in READS]
    if (
        len(main),
        len(linked),
        counts[0]["pass"],
        counts[0]["unknown"],
        sum(r["sequence"] == 2 for r in linked),
        counts[1]["pass"],
        counts[1]["unknown"],
    ) != EXPECT:
        raise ValueError("Unexpected roster totals")
    return linked


def endpoints(linked, reading):
    by = defaultdict(list)
    for a in linked:
        by[a["parent"]].append(a)
    profiles = {}
    for parent, all_rows in by.items():
        first = all_rows[0]
        second = all_rows[1] if len(all_rows) > 1 else {}
        counts = Counter(a[reading] for a in all_rows)
        outcome = first[reading]
        repeat = second.get(reading, "absent")
        profiles[parent] = {
            "read": reading,
            "parent": parent,
            "drug": first["name"],
            "trial": first["trial"],
            "family": first["family"],
            "outcome": outcome,
            "hit": int(outcome == "pass"),
            "miss": int(outcome == "fail"),
            "unknown": int(outcome == "unknown"),
            "large": int(outcome == "pass" and first["larger"] == "yes"),
            "flag": int(bool(first["earlier_flag"])),
            "gap": int(bool(first["gaps"])),
            "extra_exit": int(first["exit_alert"] == "yes"),
            "unknown_exit": int(first["exit_alert"] == "unknown"),
            "any_flag": int(first["any_flag"]),
            "second_trial": second.get("trial", ""),
            "second": repeat,
            "yes2": int(repeat == "pass"),
            "miss2": int(repeat == "fail"),
            "unknown2": int(repeat == "unknown"),
            "absent2": int(repeat == "absent"),
            "both": int(outcome == repeat == "pass"),
            "both_large": int(
                outcome == repeat == "pass"
                and first["larger"] == second.get("larger") == "yes"
            ),
            "flag2": int(bool(second.get("earlier_flag"))),
            "exit2": int(second.get("exit_alert") == "yes"),
            "studies": len(all_rows),
            "positive": counts["pass"],
            "negative": counts["fail"],
            "unresolved": counts["unknown"],
            "low": counts["pass"] / len(all_rows),
            "high": 1 - counts["fail"] / len(all_rows),
        }
    return profiles


def chance(n, h, k, x):
    return sum(
        math.comb(h, j) * math.comb(n - h, k - j) for j in range(x, min(k, h) + 1)
    ) / math.comb(n, k)


def lists(study):
    result = defaultdict(list)
    for row in src.read(P / "predictions.csv"):
        parent = row["parent"]
        obs = study[parent]
        if row["name"] != obs["drug"] or row["trial"] != obs["trial"]:
            raise ValueError("Wrong molecule")
        result[tuple(row[k] for k in ranks.KEYS)].append(row)
    for rows in result.values():
        ordered = sorted(rows, key=lambda r: r["parent"])
        exp = ranks.cut([float(r["score"]) for r in ordered], K)
        if len(rows) != len(study) or set(select(rows, "parent")) != set(study):
            raise ValueError("Changed roster")
        for rank, (i, z) in enumerate(exp):
            actual = rows[rank]
            if actual["parent"] != ordered[i]["parent"] or any(
                str(v) != actual[k] for k, v in z.items()
            ):
                raise ValueError("Cut changed")
    for name in CONTROLS:
        if sb.key(name) not in result:
            raise ValueError("Missing baseline")
    return result


def weights(rows, fractional=False):
    return {
        a["parent"]: float(a["share"]) if fractional else int(a["picked"] == "True")
        for a in rows
    }


def agreement(rows, obs):
    v = {r["parent"]: float(r["score"]) for r in rows}
    a = [
        0.5 if v[p] == v[q] else float(v[p] > v[q])
        for p, t in obs.items()
        if t["hit"]
        for q, u in obs.items()
        if u["miss"] and t["family"] != u["family"]
    ]
    return len(a), sum(a) / len(a) if a else ""


def delta(a, b, obs):
    if set(a) != set(b) or set(obs) != set(b):
        raise ValueError("Compare identical rosters")
    groups = defaultdict(float)
    overlap = 0
    lo = 0
    hi = 0
    for k, r in obs.items():
        overlap += min(a[k], b[k])
        d = a[k] - b[k]
        groups[r["family"]] += d * r["hit"]
        if r["unknown"]:
            lo += min(0, d)
            hi += max(0, d)
    gain = math.fsum(groups.values())
    return {
        "shared": overlap,
        "gain": gain,
        "low": gain + lo,
        "high": gain + hi,
        "drop_low": gain - max(groups.values()),
        "drop_high": gain - min(groups.values()),
    }


FIELDS = [
    "hit",
    "miss",
    "unknown",
    "large",
    "flag",
    "gap",
    "extra_exit",
    "unknown_exit",
    "any_flag",
    "yes2",
    "miss2",
    "unknown2",
    "absent2",
    "both",
    "both_large",
    "flag2",
    "exit2",
]


def tally(a, obs):
    return {k: sum(a[i] * obs[i][k] for i in obs) for k in FIELDS}


def compare(a, b, obs):
    x = delta(a, b, obs)
    av = tally(a, obs)
    bv = tally(b, obs)
    x.update(
        missing_delta=av["unknown"] - bv["unknown"],
        flag_delta=av["any_flag"] - bv["any_flag"],
    )
    x["better"] = (
        x["gain"] >= 1 - 1e-12
        and x["low"] > 1e-12
        and max(x["missing_delta"], x["flag_delta"]) <= 1e-12
    )
    return x


def detail(key, rows, obs, base):
    a = weights(rows)
    frac = weights(rows, True)
    t = tally(a, obs)
    picked = [v for v in rows if a[v["parent"]]]
    group = ranks.group(*key)
    pair_n, pair_score = agreement(rows, obs)
    h = sum(r["hit"] for r in obs.values())
    return dict(
        **group,
        **t,
        first=picked[0]["name"],
        top_hit=obs[picked[0]["parent"]]["hit"],
        picks="|".join(r["name"] for r in picked),
        known_pairs=pair_n,
        pair_agreement=pair_score,
        first_signal_rank=min(
            (int(r["rank"]) for r in rows if obs[r["parent"]]["hit"]), default=""
        ),
        fractional_hits=tally(frac, obs)["hit"],
        fractional_unknowns=tally(frac, obs)["unknown"],
        chance=chance(len(obs), h, K, t["hit"]),
        changed=K - sum(base[i] * a[i] for i in a),
        low=t["hit"] / K,
        high=(t["hit"] + t["unknown"]) / K,
        all_studies_low=sum(a[i] * obs[i]["low"] for i in a) / K,
        all_studies_high=sum(a[i] * obs[i]["high"] for i in a) / K,
    )


def score(read, linked):
    observed = endpoints(linked, read)
    panels = lists(observed)
    start = weights(panels[sb.key("starter")])
    scores = {
        k: dict(read=read, **detail(k, r, observed, start)) for k, r in panels.items()
    }
    comparisons = []
    decisions = []
    indicators = []
    for name in sb.VERSIONS:
        key = sb.key(name)
        if key not in panels:
            decisions.append(
                {
                    "read": read,
                    "version": name,
                    "status": "incomplete",
                    "controls_beaten": "",
                    "strict_controls_beaten": "",
                    "two_seeds_gain": "",
                    "qualifies": "",
                    "stricter": "",
                }
            )
            continue
        gain = {}
        for other in CONTROLS:
            for fractional in [False, True]:
                a = weights(panels[key], fractional)
                b = weights(panels[sb.key(other)], fractional)
                test = compare(a, b, observed)
                comparisons.append(
                    dict(
                        read=read,
                        version=name,
                        reference=other,
                        fractional=fractional,
                        **test,
                    )
                )
                if not fractional:
                    gain[other] = test["better"]
        original = sum(gain[other] for other in STRICT)
        better = sum(gain.values())
        ok = all(
            scores["both", name, str(s), "1200"]["hit"]
            > scores[sb.key("starter")]["hit"]
            for s in ranks.f.SEEDS
        )
        decisions.append(
            {
                "read": read,
                "version": name,
                "status": "finished",
                "controls_beaten": original,
                "strict_controls_beaten": better,
                "two_seeds_gain": ok,
                "qualifies": original == len(STRICT) and ok,
                "stricter": better == len(CONTROLS) and ok,
            }
        )
    for key, panel in panels.items():
        if key[0] != "both" or key[3] not in {"1200", ""}:
            continue
        for r in panel:
            data = observed[r["parent"]]
            indicators.append(
                dict(
                    **{k: r[k] for k in ranks.KEYS},
                    rank=r["rank"],
                    picked=r["picked"],
                    share=r["share"],
                    **data,
                )
            )
    return (
        list(observed.values()),
        list(scores.values()),
        comparisons,
        decisions,
        indicators,
    )


def evaluate(check):
    ranks.locked()
    linked = evidence()
    src.save(P / "trials.csv", linked, check)
    results = {
        key: [] for key in ["parents", "scores", "differences", "decision", "review"]
    }
    for read in READS:
        for rows, add in zip(results.values(), score(read, linked), strict=True):
            rows.extend(add)
    for key, rows in results.items():
        src.save(P / (key + ".csv"), rows, check)
    src.save(
        sb.ROUND / "outcomes.csv",
        [
            {"id": r["parent"], "outcome": r["original"]}
            for r in linked
            if r["sequence"] == 1
        ],
        check,
    )
    info = {
        "panel": D,
        "inputs": {k: src.digest(HERE / k) for k in INPUTS + [Path(__file__).name]},
        "outputs": {k: src.digest(P / (k + ".csv")) for k in [*results, "trials"]},
    }
    src.store_json(P / "audit.json", info, check)
    print(D, len(linked), "trials", len(results["scores"]), "lists across two reads")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    evaluate(cli.parse_args().check)
