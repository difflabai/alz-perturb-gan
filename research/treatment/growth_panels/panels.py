"""External checks of measured growth. Missing levels never become favorable results."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "media_limits"))
from limits import MISSING, audit, resolve

SITE = json.loads((ROOT / "extended/summary.json").read_text())["study"]
LUNG = SITE == "copd"
BONE = SITE == "osteo"
SCREENS = ("legacy", "HTS384", "CTRP")
PRISM = "PRISM"
SPLIT = 80
OLD = "earlier PRISM"
MISSING_LEVEL = "no match"
WARNING = "below 80%"
KEPT = "at least 80%"
CUTOFF = {"legacy": 30, "HTS384": 30, "CTRP": 100, "PRISM": 100, OLD: 100}


def save(file, rows, check=False, fields=None):
    data = audit.dump(rows, fields)
    if check:
        if (HERE / file).read_text() != data:
            raise ValueError(f"Stale {file}")
    else:
        (HERE / file).write_text(data)


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {name}")


def read(tag):
    return audit.read((ROOT / tag) if "/" in tag else HERE / tag)


def unique(rows, key="key"):
    out = {r[key]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate entry")
    return out


def numeric(r, field, mult=1):
    if r.get(field) in ("", None):
        return None
    v = float(r[field]) * mult
    if not math.isfinite(v):
        raise ValueError("Nonfinite reading")
    return v


def load():
    entire = unique(
        [
            r
            for r in read("extended/enrolled.csv")
            if r["group"] in {"added", "original"}
        ]
    )
    now = unique(read("exposure_gaps/current.csv"))
    if entire.keys() != now.keys():
        raise ValueError("Cohort")
    for k, r in entire.items():
        if now[k]["name"] != r["name"]:
            raise ValueError("Name mismatch")
    catalog = {}
    for file, kind, identifier in [
        ("parents.csv", "nci", "NSC"),
        ("ct_drugs.csv", "ctrp", "master_cpd_id"),
    ]:
        for r in read(file):
            code = (kind, r[identifier])
            if r["inchikey"] != entire[r["key"]]["inchikey"] or code in catalog:
                raise ValueError("Material mismatch")
            catalog[code] = r["key"]
    raw = defaultdict(lambda: defaultdict(list))
    for file in ["prism.csv", "nci.csv", "ctrp.csv", "earlier.csv"]:
        for r in read(file):
            k = r["key"]
            if k not in entire:
                raise ValueError("Unknown parent")
            if file == "prism.csv":
                row = {
                    "dose": float(r["anchor"]),
                    "n_ptc": int(r["lines"]),
                    "screen": PRISM,
                    "ptc": numeric(r, "panel", 100),
                    "lung_ptc": numeric(r, "A549", 100),
                    "bone_ptc": None,
                }
                row["upper"] = float(r["high"])
            elif file == "earlier.csv":
                row = {
                    "dose": float(r["dose"]),
                    "n_ptc": int(r["n_ptc"]),
                    "screen": OLD,
                    "ptc": numeric(r, "ptc"),
                    "lung_ptc": numeric(r, "lung_ptc"),
                    "bone_ptc": None,
                    "upper": float(r["dose"]),
                }
                ref = next(v for v in raw[k][PRISM] if v["dose"] == row["dose"])
                for name in ["ptc", "lung_ptc"]:
                    old, core = numeric(r, "repeat_" + name), ref[name]
                    if old != core and (
                        old is None
                        or core is None
                        or not math.isclose(old, core, abs_tol=1e-11)
                    ):
                        raise ValueError("Earlier and current runs are not aligned")
            else:
                ids = ("nci", "nscs") if file == "nci.csv" else ("ctrp", "records")
                if not all(catalog[ids[0], z] == k for z in r[ids[1]].split("|")):
                    raise ValueError("Changed compound ID")
                row = {
                    c: numeric(r, c)
                    for c in [
                        "dose",
                        "ptc",
                        "net",
                        "lung_ptc",
                        "lung_net",
                        "bone_ptc",
                        "ptc_limited",
                        "net_limited",
                        "lung_ptc_limited",
                        "lung_net_limited",
                    ]
                }
                row.update(
                    screen=r["screen"],
                    n_ptc=int(r["n_ptc"]),
                    n_net=int(r.get("n_net", 0)),
                    upper=row["dose"],
                )
            if row["dose"] <= 0 or row["screen"] not in CUTOFF:
                raise ValueError("Condition")
            raw[k][row["screen"]].append(row)
    for samples in raw.values():
        for values in samples.values():
            unique(values, "dose")
            values.sort(key=lambda v: v["dose"])
    return now, raw


def ratio(x, y):
    return max(x / y, y / x)


def outcome(*values):
    if any(v is not None and v < SPLIT for v in values):
        return WARNING
    if not values or None in values:
        return MISSING_LEVEL
    return KEPT


def merge_states(values):
    if WARNING in values:
        return WARNING
    if MISSING_LEVEL in values or not values:
        return MISSING_LEVEL
    return KEPT


def state(r, lung=False, bone=False, limited=False):
    if r is None:
        return MISSING_LEVEL
    kind = r["screen"]
    metrics = ["ptc"] if kind in (PRISM, "CTRP", OLD) else ["ptc", "net"]
    vals = []
    for name in metrics:
        if r["n_" + name] < CUTOFF[kind]:
            continue
        suffix = "_limited" if limited and kind not in (PRISM, "CTRP", OLD) else ""
        vals.append(r[name + suffix])
        if lung:
            vals.append(r["lung_" + name + suffix])
        if bone and kind == "CTRP":
            vals.append(r["bone_ptc"])
    if len(vals) != len(metrics) * (1 + int(lung) + int(bone and kind == "CTRP")):
        return MISSING_LEVEL
    return outcome(*vals)


def closest(rows, goal, limit=2):
    return min(
        (
            r
            for r in rows
            if ratio(r["dose"], goal) <= limit
            and r["n_ptc"] >= CUTOFF[r["screen"]]
            and (
                r["screen"] in (PRISM, "CTRP", OLD) or r["n_net"] >= CUTOFF[r["screen"]]
            )
        ),
        key=lambda t: (ratio(t["dose"], goal), t["dose"]),
        default=None,
    )


def benchmark(now, raw):
    shared = {
        (r["key"], r["screen"], float(r["dose"]), float(r["anchor"])): r
        for r in read("shared.csv")
    }
    records = []
    for k in sorted(raw):
        tests = raw[k]
        for primary in tests[PRISM]:
            dose = primary["dose"]
            if primary["ptc"] is None:
                continue
            for screen in (*SCREENS, OLD):
                comp = closest(tests[screen], dose)
                if not comp:
                    continue
                match = shared.get((k, screen, comp["dose"], dose))
                p = primary["ptc"]
                ref = comp["ptc"]
                entry = {
                    "key": k,
                    "name": now[k]["name"],
                    "screen": screen,
                    "prism_level": dose,
                    "panel_level": comp["dose"],
                    "fold": ratio(dose, comp["dose"]),
                    "prism_cells": primary["n_ptc"],
                    "other_cells": comp["n_ptc"],
                    "prism": p,
                    "ptc": ref,
                    "net": comp.get("net"),
                    "prism_lung": primary["lung_ptc"],
                    "ptc_lung": comp["lung_ptc"],
                    "net_lung": comp.get("lung_net"),
                    "same_cells": int(match["common_cells"]) if match else "",
                    "same_prism": numeric(match, "prism") if match else None,
                    "same_ptc": numeric(match, "ptc") if match else None,
                    "same_net": numeric(match, "net") if match else None,
                    "excluded_extremes_change": int(
                        state(comp, limited=True) != state(comp)
                    ),
                    "full_warning": int(state(comp) == WARNING),
                    "prism_warning": int(p < SPLIT),
                }
                records.append(entry)
    return records


def metrics(rows, reference, field):
    usable = [
        v for v in rows if v.get(reference) is not None and v.get(field) is not None
    ]
    if not usable:
        return None
    grouped = defaultdict(list)
    for r in usable:
        grouped[r["key"]].append(r)

    def equal_drugs(fun):
        return mean(mean(fun(v) for v in g) for g in grouped.values())

    def low(r):
        return r[reference] < SPLIT

    def other(r):
        return r[field] < SPLIT

    return {
        "medicines": len(grouped),
        "observations": len(usable),
        "both_warn": sum(low(v) and other(v) for v in usable),
        "only_prism": sum(low(v) and not other(v) for v in usable),
        "only_other": sum(not low(v) and other(v) for v in usable),
        "neither": sum(not low(v) and not other(v) for v in usable),
        "agreement": equal_drugs(lambda v: low(v) == other(v)),
        "always_no_warning": equal_drugs(lambda v: not low(v)),
        "mae_points": equal_drugs(lambda v: abs(v[reference] - v[field]))
        if field != "full_warning"
        else "",
    }


def summaries(rows):
    result = []
    for label, limit in [
        ("within twofold", 2),
        ("within sqrt2", math.sqrt(2)),
        ("same nominal", 1),
    ]:
        for screen in (*SCREENS, OLD):
            sample = [r for r in rows if r["fold"] <= limit and r["screen"] == screen]
            for ref, metric in [
                ("prism", "ptc"),
                ("prism", "net"),
                ("prism", "full_warning"),
                ("prism_lung", "ptc_lung"),
                ("prism_lung", "net_lung"),
                ("same_prism", "same_ptc"),
                ("same_prism", "same_net"),
            ]:
                values = sample
                if metric == "full_warning":
                    values = [
                        dict(v, full_warning=0 if v["full_warning"] else 100)
                        for v in sample
                    ]
                scores = metrics(values, ref, metric)
                if scores:
                    result.append(
                        {
                            "distance": label,
                            "screen": screen,
                            "baseline": ref,
                            "field": metric,
                            **scores,
                        }
                    )
    return result


def requests():
    results = []
    seen = set()
    for label, file, high, low in [
        ("original", "exposure_gaps/pairs.csv", "higher_uM", "lower_uM"),
        ("planned", "exposure_gaps/measurements.csv", "high_gene_uM", "low_gene_uM"),
        ("binding", "media_limits/review.csv", "start_inclusive_uM", "low_uM"),
    ]:
        for r in read(file):
            if r.get("active", "1") != "1":
                continue
            k = r["key"]
            x, y = float(r[high]), float(r[low])
            if x < 2 * y or y <= 0:
                raise ValueError("Pair separation")
            if (label, k, x, y) in seen:
                continue
            seen.add((label, k, x, y))
            results.append(
                {
                    "kind": label,
                    "name": r["name"],
                    "key": k,
                    "high_uM": x,
                    "low_uM": y,
                    "gene_and_growth": r.get("result", r.get("direct", "unfinished")),
                    "particle": r.get(
                        "profile_result", r.get("particle", "unfinished")
                    ),
                }
            )
    return results


def observed(r, lung=LUNG, bone=BONE):
    return state(r, lung=lung, bone=bone)


def match(test, samples):
    out = []
    for source in (*SCREENS, PRISM, OLD):
        rows = samples[source]
        linked = dict(test, screen=source)
        levels = []
        notes = []
        tight = True
        for half in ("high", "low"):
            goal = test[half + "_uM"]
            value = closest(rows, goal)
            if value:
                levels.append(value["dose"])
            d = ratio(value["dose"], goal) if value else None
            tight = tight and d is not None and d <= math.sqrt(2)
            call = observed(value)
            notes.append(call)
            finite = (value or {}).get
            linked.update(
                {
                    half + "_match": finite("dose"),
                    half + "_ratio": d,
                    half + "_ptc": finite("ptc"),
                    half + "_net": finite("net"),
                    half + "_A549": finite("lung_ptc"),
                    half + "_A549_net": finite("lung_net"),
                    half + "_THP1": finite("bone_ptc"),
                    half + "_lines": finite("n_ptc"),
                    half + "_state": call,
                }
            )
        same = len(levels) == 2 and levels[0] == levels[1]
        call = merge_states(notes)
        complete = len(set(levels)) == 2 and MISSING_LEVEL not in notes
        linked.update(
            {
                "one_reading_reused": int(same),
                "two_distinct": int(complete),
                "within_sqrt2": int(tight and complete),
                "check": WARNING
                if call == WARNING
                else (KEPT if complete else MISSING_LEVEL),
            }
        )
        out.append(linked)
    return out


def prior_result(items):
    tested = [r for r in items if r["screen"] in SCREENS]
    positive = [r for r in tested if r["check"] == KEPT]
    negative = [r for r in tested if r["check"] == WARNING]
    if negative:
        return "disagreement" if positive else "growth warning"
    if positive:
        return "both levels covered"
    if any(r["high_match"] or r["low_match"] for r in tested):
        return "partial coverage"
    return "no other readings"


def conflicts(samples, target, lung=LUNG, bone=BONE):
    return [
        r
        for s in (*SCREENS, PRISM, OLD)
        for r in samples[s]
        if ratio(r["dose"], target) <= 2 and state(r, lung=lung, bone=bone) == WARNING
    ]


def examine(now, raw):
    cases = []
    records = []
    for test in requests():
        key = test["key"]
        if test["name"] != now[key]["name"]:
            raise ValueError("Identity")
        full = match(test, raw[key])
        records.extend(full)
        result = {r["screen"]: r["check"] for r in full}
        warn = {
            r["screen"]
            for level in [test["high_uM"], test["low_uM"]]
            for r in conflicts(raw[key], level)
        }
        cases.append(
            {
                **test,
                **result,
                "external": prior_result(full),
                "any_warning_nearby": "|".join(sorted(warn)),
                "independent_sets": sum(
                    r["two_distinct"] for r in full if r["screen"] in SCREENS
                ),
                "external_tight": sum(
                    r["within_sqrt2"] for r in full if r["screen"] in SCREENS
                ),
                "cell_line_warning": int(
                    any(
                        r[t + "_THP1"] is not None and r[t + "_THP1"] < 80
                        for r in full
                        for t in ("high", "low")
                    )
                )
                if BONE
                else None,
            }
        )
    return cases, records


def allowed(proposed, prior, lo, hi):
    # Only count a plan if those levels would actually be selected. A completed
    # measurement already near the requested level belongs in the original audit.
    if any(ratio(v, r["dose"]) <= 1.1 for v in proposed for r in prior):
        return False
    points = sorted([r["dose"] for r in prior] + list(proposed))
    for limit in {lo, hi, *(d for d in points if lo < d < hi)}:
        highest = max(v for v in points if v <= limit)
        lower = max((v for v in points if v <= highest / 2), default=0)
        if (highest, lower) != proposed:
            return False
    return True


def labels(k, picks):
    tags = [label for label, ids in picks.items() if k in ids]
    return {
        "initial_lists": len(tags),
        "particle_first": int("ParticleGAN" in tags),
        "particle_repeat": int("ParticleGAN repeat" in tags),
        "cellgemma_measured": int("CellGemma measured" in tags),
        "cellgemma_generated": int("CellGemma generated" in tags),
    }


def next_tests(now, raw):
    existing = {r["key"] for r in read("exposure_gaps/measurements.csv")}
    data = resolve.profiles()
    picks = json.loads(
        (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if any(len(set(v)) != 10 for v in picks.values()):
        raise ValueError("Model selections")
    options = []
    anchors = defaultdict(list)
    for entry in read("media_limits/sources.csv"):
        anchors[entry["key"]].append(
            (float(entry["free_min_uM"]), float(entry["free_max_uM"]))
        )
    for k, r in now.items():
        if r["result"] != MISSING or r["reference"] in ("none", "total upper bound"):
            continue
        lo, hi = float(r["free_peak_min_uM"]), float(r["free_peak_max_uM"])
        if lo <= 0:
            continue
        for screen in SCREENS:
            source = raw[k][screen]
            levels = sorted(
                [
                    v["dose"]
                    for v in source
                    if v["dose"] <= min(lo, 10) and observed(v) == KEPT
                ],
                reverse=True,
            )
            for a, b in combinations(levels, 2):
                if b * 2 > a:
                    continue
                same = allowed((a, b), data[k], lo, hi)
                warn = {v["screen"] for d in (a, b) for v in conflicts(raw[k], d)}
                blocked = BLOCKED.get(k, "")
                stable = all(
                    a <= l and allowed((a, b), data[k], l, h) for l, h in anchors[k]
                )
                inside = [v for v in data[k] if b < v["dose"] < a]
                item = {
                    "key": k,
                    "name": r["name"],
                    "screen": screen,
                    "low_uM": b,
                    "high_uM": a,
                    "peak_low": lo,
                    "peak_high": hi,
                    "prior_plan": int(k in existing),
                    "picked_both": int(same),
                    "conflicts": "|".join(sorted(warn)),
                    "eligible": int(not warn and same and k not in existing),
                    "study_check": int(stable),
                    "halved": int(a <= lo / 2),
                    "intervening_misses": sum(t["outcome"] == "fail" for t in inside),
                    "target_margin": a / lo,
                    "parent_review": blocked,
                }
                options.append(item)
    chosen = {}
    for m in sorted(
        options, key=lambda v: (v["key"], -v["high_uM"], -v["low_uM"], v["screen"])
    ):
        if not m["eligible"]:
            continue
        k = m["key"]
        if k in chosen:
            continue
        all_matches = match(m, raw[k])
        backing = [
            r["screen"]
            for r in all_matches
            if r["check"] == KEPT and r["screen"] in SCREENS
        ]
        chosen[k] = {
            **m,
            **labels(k, picks),
            "also_covered_by": "|".join(x for x in backing if x != m["screen"]),
        }
    return options, sorted(chosen.values(), key=lambda r: r["name"])


def priority(now, raw, checks, extra):
    choices = {
        m["key"]: m for m in extra if m["study_check"] and not m["parent_review"]
    }
    grouped = defaultdict(list)
    for r in checks:
        grouped[r["key"]].append(r)
    for key, r in now.items():
        q = grouped[key]
        plan = next((v for v in q if v["kind"] == "planned"), {})
        alt = choices.get(key, {})
        yield {
            "key": key,
            "name": r["name"],
            "lab": r["result"],
            "gap": r["gap"],
            "screens": "|".join(s for s in SCREENS if raw[key][s]),
            "current_plan": plan.get("external", ""),
            "warnings_near_plan": plan.get("any_warning_nearby", ""),
            "earlier_checks": "|".join(
                sorted({v["external"] for v in q if v["kind"] == "original"})
            ),
            "if_binding_changed": "|".join(
                sorted({v["external"] for v in q if v["kind"] == "binding"})
            ),
            "new_high_uM": alt.get("high_uM", ""),
            "new_low_uM": alt.get("low_uM", ""),
            "new_panel": alt.get("screen", ""),
            "also_covered_by": alt.get("also_covered_by", ""),
            "intervening_misses": alt.get("intervening_misses", ""),
            "within_half_peak": alt.get("halved", ""),
            "other_study_or_parent_review": next(
                (
                    v["parent_review"] or "different blood estimates"
                    for v in extra
                    if v["key"] == key and not alt
                ),
                "",
            ),
            "other_runs": int(bool(raw[key][OLD])),
        }


BLOCKED = {"CHEMBL1401": "parent not detected in human oral study"}
OPTION = [
    "key",
    "name",
    "screen",
    "low_uM",
    "high_uM",
    "peak_low",
    "peak_high",
    "prior_plan",
    "picked_both",
    "conflicts",
    "eligible",
    "study_check",
    "halved",
    "intervening_misses",
    "target_margin",
    "parent_review",
]
TAGS = [
    "initial_lists",
    "particle_first",
    "particle_repeat",
    "cellgemma_measured",
    "cellgemma_generated",
    "also_covered_by",
]


def run(check):
    verify()
    now, raw = load()
    cross = benchmark(now, raw)
    save("match.csv", cross, check)
    save("benchmark.csv", summaries(cross), check)
    cases, panels = examine(now, raw)
    save("pairs.csv", cases, check)
    save("observations.csv", panels, check)
    options, chosen = next_tests(now, raw)
    save("options.csv", options, check, OPTION)
    save("candidate_pairs.csv", chosen, check, OPTION + TAGS)
    proposed = [r for r in chosen if r["study_check"] and not r["parent_review"]]
    save("proposed.csv", proposed, check, OPTION + TAGS)
    readings = []
    for p in proposed:
        actual = match(p, raw[p["key"]])
        primary = next(r for r in actual if r["screen"] == p["screen"])
        if (
            primary["check"] != KEPT
            or primary["low_ratio"] != 1
            or primary["high_ratio"] != 1
        ):
            raise ValueError("Missing source data")
        for row in actual:
            row["selected_screen"] = p["screen"]
        readings.extend(actual)
    save("proposed_readings.csv", readings, check)
    # Show all flags, including the ones an analysis restricted to the closest observation would miss.
    flags = []
    for c in cases:
        for half in ("high", "low"):
            goal = c[half + "_uM"]
            for item in conflicts(raw[c["key"]], goal):
                flags.append(
                    {
                        **{
                            k: c[k]
                            for k in ("key", "name", "kind", "high_uM", "low_uM")
                        },
                        "level": half,
                        "screen": item["screen"],
                        "observed_uM": item["dose"],
                        "ratio": ratio(goal, item["dose"]),
                        **{
                            f: item.get(f)
                            for f in [
                                "n_ptc",
                                "ptc",
                                "net",
                                "lung_ptc",
                                "lung_net",
                                "bone_ptc",
                            ]
                        },
                    }
                )
    save("warnings.csv", flags, check)
    save("coverage.csv", list(priority(now, raw, cases, chosen)), check)
    print(Counter((r["kind"], r["external"]) for r in cases))
    print("New", len(chosen), [m["name"] for m in chosen])
    print(
        "Existing with nearby warnings",
        [
            r["name"]
            for r in cases
            if r["kind"] == "planned" and r["any_warning_nearby"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
