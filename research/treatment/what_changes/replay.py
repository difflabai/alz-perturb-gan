"""Check every possible drug-level selection with the previously measured readouts."""

import argparse
import json
import math
import sys
from bisect import bisect_right
from collections import defaultdict
from itertools import combinations
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "missing_levels"))
import measurements as lab

STUDY = lab.STUDY
VIEWS = ("profile", "wells")
GAP = "Too little data"
MIXED = "Depends on the study"
MISS = "Fell short"
NOPAIR = "no pair"
FAIL = "gene change fell short"
WARN = "growth warning"
UNKNOWN = "growth missing"
POSSIBLE = "both checks possible"
ORDER = (NOPAIR, FAIL, WARN, UNKNOWN, POSSIBLE)
FAILED = {FAIL, WARN}
RANKINGS = ("ParticleGAN", "ParticleGAN repeat")
CYCLES = (
    "primary",
    "gene",
    "particle",
    "both",
    "individual",
    "both_data",
    "any_pair",
    "repeated",
    "no_reuse",
    "independent",
    "consistent",
)
read = lab.read
index = lab.index


def emit(name, rows, check, fields=None):
    lab.emit(str(BASE / name), rows, check, fields)


def local(name):
    return read(str(BASE / name))


def inputs():
    now = index(read("parent_levels/current.csv"))
    cohort, _, data = lab.load()
    if now.keys() != cohort.keys() or any(
        now[k]["name"] != v["name"] for k, v in cohort.items()
    ):
        raise ValueError("roster mismatch")
    if {r["result"] for r in now.values()} - {GAP, MIXED, MISS}:
        raise ValueError("decision changed")
    return now, data


def lists():
    p = json.loads((ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text())
    if len(p) != 33 or any(len(set(v)) != 10 or len(v) != 10 for v in p.values()):
        raise ValueError("frozen list changed")
    return {m: set(v) for m, v in p.items()}


def verify(data, now):
    # Independently recover the score and plate evidence for each measured level.
    c = lab.cutoffs()
    profiles = lab.byunit(
        [r for r in read("extended/concentrations.csv.gz") if r["key"] in now]
    )
    signals = lab.byunit(
        [r for r in read("extended/signals.csv.gz") if r["key"] in now]
    )
    indiv = lab.byunit(
        [r for r in read("individual_wells/levels.csv.gz") if r["role"] == "listed"]
    )
    excluded = lab.held_wells()
    qc = defaultdict(set)
    for r in read("quality/wells.csv.gz"):
        if r["profile_pass"] == "1" and r["qc_pass"] == "1":
            qc[lab.unit(r)].add(r["rna_plate"])
    plates = defaultdict(set)
    for r in read("individual_wells/plates.csv.gz"):
        if r["key"] in now:
            plates[lab.unit(r)].add(r["rna_plate"])
    if (
        set(qc) != set(profiles)
        or set(plates) != set(indiv)
        or set(profiles) != set(signals)
    ):
        raise ValueError("plate records missing")
    control = read("individual_wells/solvent_wells.csv.gz")
    cuts = index(read("individual_wells/cutoffs.csv"), "view")
    totals = []
    for view, source, series, cut, pcut in [
        ("profile", profiles, qc, c["score"], c["score"]),
        ("wells", indiv, plates, c["direct"], c["separate"]),
    ]:
        keep = {
            (k, d)
            for k, d in source
            if now[k]["gap"] != "material"
            and (view == "profile" or (k, d) not in excluded)
        }
        if keep != {
            (k, d) for (m, k), doses in data.items() if m == view for d in doses
        }:
            raise ValueError("wrong eligibility")
        for unit in sorted(keep):
            k, d = unit
            x = data[view, k][d]
            v = source[unit]
            direct = float(v["score" if view == "profile" else "direct"])
            pg = float((signals if view == "profile" else indiv)[unit]["separate"])
            if (
                x.direct != (direct > cut)
                or x.particle != (pg > pcut)
                or x.score != direct
                or x.pg_score != pg
            ):
                raise ValueError("score")
            if (
                x.growth != v["growth"]
                or x.anchor != lab.optional(v["anchor"])
                or x.plates != len(series[unit])
            ):
                raise ValueError("guides")
        for name, ref, threshold in [
            ("direct", "direct", cut),
            ("particle", "separate", pcut),
        ]:
            ctrl = [float(x[ref]) for x in control] if view == "wells" else []
            alarms = sum(x > threshold for x in ctrl)
            if ctrl and (len(ctrl), alarms) != (
                int(cuts[ref]["solvents"]),
                int(cuts[ref]["solvent_hits"]),
            ):
                raise ValueError("solvent calibration")
            totals.append(
                {
                    "view": view,
                    "reference": name,
                    "cutoff": threshold,
                    "medicines": len({k for k, d in keep}),
                    "drug_levels": len(keep),
                    "unique_plates": len(set().union(*(series[p] for p in keep))),
                    "plate_level_combinations": sum(len(series[p]) for p in keep),
                    "single_plate": sum(len(series[p]) == 1 for p in keep),
                    "solvent_observations": len(ctrl) if ctrl else "",
                    "solvent_above": alarms if ctrl else "",
                }
            )
    return totals, indiv


def sources(now):
    groups = defaultdict(list)

    def add(k, label, identifier, start, end, active):
        a, b = float(start), float(end)
        if k not in now or not 0 <= a <= b or not math.isfinite(b):
            raise ValueError("source")
        groups[k].append((label, identifier, a, b, active))

    updated = set(index(read("plasma_review/updates.csv"))) | set(
        index(read("parent_levels/updates.csv"))
    )
    for r in read("media_limits/sources.csv"):
        add(
            r["key"],
            "reference",
            r["record"],
            r["free_min_uM"],
            r["free_max_uM"],
            r["active"] == "1" and r["key"] not in updated,
        )
    for r in read("plasma_review/bounds.csv"):
        if r["action"] in {"new", "binding"}:
            add(
                r["key"],
                "plasma",
                r["source_id"],
                r["free_lower_uM"],
                r["free_upper_uM"],
                True,
            )
    for r in read("parent_levels/bounds.csv"):
        add(
            r["key"],
            "reviewed",
            r["source_id"],
            r["free_lower_uM"],
            r["free_upper_uM"],
            r["action"] == "new",
        )
    for r in read("parent_levels/alternatives.csv"):
        add(
            r["key"],
            "comparison",
            r["group_id"],
            r["free_lower_uM"],
            r["free_upper_uM"],
            False,
        )
    for r in read("source_check/checked.csv"):
        add(r["key"], "additional", r["arm"], r["free_min_uM"], r["free_max_uM"], False)
    for k, v in now.items():
        if v["gap"] == "material":
            continue
        active = [r for r in groups[k] if r[-1]]
        for field, limit in [
            ("free_peak_min_uM", min((x[2] for x in active), default=None)),
            ("free_peak_max_uM", max((x[3] for x in active), default=None)),
        ]:
            if lab.optional(v[field]) != limit:
                raise ValueError((k, field, v[field], limit))
    return groups


def verdict(h, l, ref):
    if not getattr(h, ref) or not getattr(l, ref):
        return FAIL
    health = {h.growth, l.growth}
    if "warning" in health:
        return WARN
    if "unknown" in health:
        return UNKNOWN
    return POSSIBLE


def select_intervals(levels):
    # A level becomes the highest exactly when the exposure ceiling reaches it.
    values = sorted(levels)
    if not all(0 < x <= 10 for x in values):
        raise ValueError("dose")
    for i, h in enumerate(values):
        j = bisect_right(values, h / 2, 0, i) - 1
        if j >= 0:
            yield h, values[j], values[i + 1] if i + 1 < len(values) else math.inf


def overlaps(a, b, low, high):
    # Selection [a,b) versus blood reference [low,high].
    return low <= high and a <= high and low < b


def shared(h, l):
    return h.anchor is not None and h.anchor == l.anchor


def repeated_miss(h, l):
    return any(not x.direct and x.plates >= 2 for x in (h, l))


def details(v):
    return {
        "dose": v.dose,
        "score": v.score,
        "particle_score": v.pg_score,
        "direct_pass": int(v.direct),
        "particle_pass": int(v.particle),
        "growth": v.growth,
        "anchor": v.anchor,
        "plates": v.plates,
        "other": v.corroborated,
        "repeated": v.repeated,
        "repeated_pg": v.repeated_pg,
        "adjusted": v.adjusted,
        "adjusted_particle": v.adjusted_pg,
    }


def interval(k, name, view, data, h, l, end, groups):
    info = {
        "key": k,
        "name": name,
        "view": view,
        "start_inclusive_uM": h,
        "end_exclusive_uM": end if math.isfinite(end) else "",
        "high_uM": h,
        "low_uM": l,
    }
    selected = []
    for label, identifier, a, b, active in groups:
        if overlaps(h, end, a, b):
            selected.append((label + " " + identifier, active, a > 0))
    info.update(
        positive_active="|".join(n for n, active, pos in selected if active and pos),
        active_upper_only="|".join(
            n for n, active, pos in selected if active and not pos
        ),
        other_positive="|".join(n for n, active, pos in selected if not active and pos),
        other_upper_only="|".join(
            n for n, active, pos in selected if not active and not pos
        ),
    )
    x, y = data[h], data[l]
    info.update({s: verdict(x, y, s) for s in ("direct", "particle", "agree")})
    info.update(share_anchor=int(shared(x, y)), repeated_miss=int(repeated_miss(x, y)))
    for side, v in [("high", x), ("low", y)]:
        info.update(
            {side + "_" + f: value for f, value in details(v).items() if f != "dose"}
        )
    return info


def plate_miss(r, cutoff):
    # A particularly conservative sensitivity. Require all raw and adjusted
    # direct readings on at least two separate plates to miss their cutoff.
    return (
        int(r["plates"]) >= 2
        and float(r["highest"]) <= cutoff
        and r["most_adjusted"] != ""
        and int(r["fewest_controls"]) >= 4
        and float(r["most_adjusted"]) <= cutoff
        and float(r["direct"]) <= cutoff
        and float(r["adjusted_direct"]) <= cutoff
    )


def replay(k, view, data, previous, all_wells, cutoff):
    selections = list(select_intervals(data))
    exhaustive = [(h, l) for l, h in combinations(sorted(data), 2) if h >= 2 * l]
    # Independent direct scan. Deliberately no shared bisect logic.
    ordered = [
        (h, l) for h, l in exhaustive if not any(l < d and 2 * d <= h for d in data)
    ]
    if sorted(ordered) != [(h, l) for h, l, end in selections]:
        raise ValueError("pair order")
    result = {
        "levels": len(data),
        "pairs": len(selections),
        "any_pairs": len(exhaustive),
    }
    if len(data) != int(previous["levels"]):
        raise ValueError("level count")
    for m, pairs in [("rule", ordered), ("any", exhaustive)]:
        if len(pairs) != int(previous[m + "_pairs"]):
            raise ValueError("pair count")
        for ref in ("direct", "particle", "agree"):
            v = max(
                (verdict(data[h], data[l], ref) for h, l in pairs),
                key=ORDER.index,
                default=NOPAIR,
            )
            if v != previous[m + "_" + ref]:
                raise ValueError("earlier decisions")
            result[m + "_" + ref] = v
        n = sum(1 for h, l in pairs if data[h].agree and data[l].agree)
        if n != int(previous[m + "_gene_agreement"]):
            raise ValueError("gene agreement")
    result["gene_only"] = result["rule_direct"] == FAIL
    result["primary"] = result["rule_direct"] in FAILED
    result["particle_only"] = result["rule_particle"] in FAILED
    result["allow_any"] = result["any_direct"] in FAILED
    result["repeated_fail"] = bool(ordered) and all(
        repeated_miss(data[h], data[l]) for h, l in ordered
    )
    result["no_reuse"] = result["primary"] and all(
        not shared(data[h], data[l]) for h, l in ordered
    )
    result["two_plates"] = (
        result["no_reuse"]
        and result["repeated_fail"]
        and all(min(data[h].plates, data[l].plates) >= 2 for h, l in ordered)
    )
    if view == "wells":
        result["strict"] = bool(ordered) and all(
            any(plate_miss(all_wells[k, d], cutoff) for d in (h, l)) for h, l in ordered
        )
    return result, selections


def exclude(a, b):
    # These are conditions excluding a success via a new blood estimate alone.
    return {
        "primary": a["primary"],
        "gene": a["gene_only"],
        "particle": a["particle_only"],
        "both": a["primary"] and a["particle_only"],
        "individual": b["primary"],
        "both_data": a["primary"] and b["primary"],
        "any_pair": a["allow_any"],
        "repeated": a["repeated_fail"],
        "no_reuse": a["no_reuse"],
        "independent": a["two_plates"],
        "consistent": a["two_plates"]
        and b["strict"]
        and b["two_plates"]
        and a["particle_only"]
        and b["particle_only"]
        and a["allow_any"]
        and b["allow_any"],
    }


def classify(r, view):
    if r["gap"] == "material":
        return "check product"
    if view["rule_direct"] == NOPAIR:
        return "need another level"
    if view["rule_direct"] == FAIL:
        return "gene target missed"
    if view["rule_direct"] == WARN:
        return "growth warning"
    if view["rule_direct"] == UNKNOWN:
        return "check growth and exposure"
    return "check exposure"


def exact_pair(q, frame, wells):
    """Keep the same two concentrations even if a different partner is selected."""
    k = q["key"]
    h, l = q["high_uM"], q["low_uM"]
    both = all(d in frame for d in (h, l))
    chosen = [
        (top, bottom, end)
        for top, bottom, end in select_intervals(frame)
        if (top, bottom) == (h, l)
    ]
    common = bool(chosen and min(chosen[0][2], q["end_exclusive_uM"] or math.inf) > h)
    out = {
        "wells_have_levels": both,
        "wells_same_rule": common,
        "wells_same_range_end": (
            chosen[0][2] if chosen and math.isfinite(chosen[0][2]) else ""
        ),
    }
    # A blank is missing. Do not treat missing adjusted readings as a failed replication.
    for label, attr in (
        ("at_two_levels_direct", "direct"),
        ("at_two_levels_pg", "particle"),
        ("both_repeated", "repeated"),
        ("both_repeated_pg", "repeated_pg"),
        ("both_adjusted", "adjusted"),
        ("both_adjusted_pg", "adjusted_pg"),
        ("all_plates_adjusted_both_views", "adjusted_repeat"),
    ):
        v = [getattr(frame[d], attr) for d in (h, l)] if both else []
        out[label] = all(v) if v and None not in v else ""
    for side, dose in [("high", h), ("low", l)]:
        row = wells.get((k, dose), {}) if dose in frame else {}
        for fld in (
            "direct",
            "separate",
            "adjusted_direct",
            "adjusted_separate",
            "plates",
            "wells",
            "fewest_controls",
            "highest",
            "most_adjusted",
            "growth",
            "anchor",
        ):
            out["wells_" + side + "_" + fld] = row.get(fld, "")
    return out


def run(check):
    now, data = inputs()
    totals, wells = verify(data, now)
    emit("inputs.csv", totals, check)
    c = lab.cutoffs()["direct"]
    saved = {(r["key"], r["view"]): r for r in read("missing_levels/windows.csv")}
    peak = sources(now)
    names = index(read("source_check/coverage.csv"))
    reviews = index(read("source_check/summary.csv"))
    pairs = defaultdict(list)
    for q in read("parent_levels/pairs.csv"):
        pairs[q["key"]].append(q)
    gapinfo = index(read("parent_levels/gaps.csv"))
    ranking = lists()
    earlier = []
    selected = []
    possible = []
    for k, r in sorted(now.items(), key=lambda t: t[1]["name"]):
        record = {
            p: r[p]
            for p in (
                "key",
                "name",
                "result",
                "gap",
                "reference",
                "free_peak_min_uM",
                "free_peak_max_uM",
            )
        }
        record.update(
            top_tens="|".join(m for m, v in ranking.items() if k in v),
            source_flag=names.get(k, {}).get("source_flag", ""),
            source_result=reviews.get(k, {}).get("result_in_groups", ""),
            earlier_question=gapinfo.get(k, {}).get("question", ""),
        )
        checked = r["gap"] != "material"
        stats = {}
        main = []
        if checked:
            for view in VIEWS:
                frame = data[view, k]
                stats[view], points = replay(k, view, frame, saved[k, view], wells, c)
                current = [
                    interval(k, r["name"], view, frame, h, l, end, peak[k])
                    for h, l, end in points
                ]
                selected.extend(current)
                if view == "profile":
                    main = current
            for q in pairs[k]:
                at = float(q["boundary_uM"])
                chosen = [
                    s
                    for s in main
                    if overlaps(
                        s["start_inclusive_uM"],
                        s["end_exclusive_uM"] or math.inf,
                        at,
                        at,
                    )
                ]
                h, l = float(q["higher_uM"]), float(q["lower_uM"])
                if len(chosen) != 1 or (chosen[0]["high_uM"], chosen[0]["low_uM"]) != (
                    h,
                    l,
                ):
                    raise ValueError("current pair")
                if (
                    q["result"]
                    != {
                        FAIL: "RNA miss",
                        WARN: "growth warning",
                        UNKNOWN: "growth missing",
                        POSSIBLE: "both clear",
                    }[chosen[0]["direct"]]
                ):
                    raise ValueError("primary outcome")
        x = stats.get("profile", {})
        reason = classify(r, x)
        record["condition"] = reason
        if checked:
            for mode in VIEWS:
                record.update({mode + "_" + name: v for name, v in stats[mode].items()})
        excluded = (
            exclude(stats["profile"], stats["wells"])
            if checked
            else dict.fromkeys(CYCLES, False)
        )
        record.update({"exclude_" + m: int(excluded[m]) for m in CYCLES})
        possible_here = [s for s in main if s["direct"] in (POSSIBLE, UNKNOWN)]
        open_here = [s for s in possible_here if s["direct"] == POSSIBLE]
        for q in possible_here:
            ceiling = lab.optional(r["free_peak_max_uM"])
            step = {
                **q,
                "result": r["result"],
                "free_min_uM": r["free_peak_min_uM"],
                "free_max_uM": r["free_peak_max_uM"],
                "factor_from_upper": q["high_uM"] / ceiling if ceiling else "",
                "wells_best_any_ceiling": stats["wells"]["rule_direct"],
                "between_with_gene_miss": sum(
                    q["low_uM"] < d < q["high_uM"] and not v.direct
                    for d, v in data["profile", k].items()
                ),
                **exact_pair(q, data["wells", k], wells),
            }
            possible.append(step)
        record.update(
            gene_pairs=len(possible_here) if checked else "",
            both_possible=len(open_here) if checked else "",
            active_positive_hits=sum(bool(s["positive_active"]) for s in open_here),
            other_positive_hits=sum(bool(s["other_positive"]) for s in open_here),
            earliest_pair=main[0]["high_uM"] if main else "",
            earliest_gene=possible_here[0]["high_uM"] if possible_here else "",
            earliest_clear=open_here[0]["high_uM"] if open_here else "",
        )
        earlier.append(record)
    if len(saved) != 2 * sum(r["gap"] != "material" for r in earlier):
        raise ValueError("material count")
    first = next(v for v in earlier if v["gap"] != "material")
    fields = list(first)
    emit("all.csv", earlier, check, fields)
    emit("intervals.csv.gz", selected, check)
    emit("possible.csv", possible, check)
    emit("gaps.csv", [r for r in earlier if r["result"] == GAP], check, fields)
    print(
        STUDY,
        len(earlier),
        len(selected),
        len(possible),
        sum(r["exclude_primary"] for r in earlier if r["result"] == GAP),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
