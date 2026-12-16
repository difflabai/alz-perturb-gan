"""Audit repeated measurements and test what stricter coverage would cost."""

import argparse
import csv
import gzip
import hashlib
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BEFORE = ROOT / "first_result"
sys.path.insert(0, str(ROOT / "bounds"))
from resolve import MISS, UNKNOWN, audit, profiles, span

FILTERS = ("two_plates", "per_profile", "all_pass")


def put(name, rows, check):
    dest = HERE / name
    data = audit.dump(rows).encode()
    if check:
        if data != dest.read_bytes():
            raise ValueError(f"File changed: {name}")
    else:
        dest.write_bytes(data)


def load():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input changed: {name}")
    with gzip.open(HERE / "wells.csv.gz", "rt") as f:
        samples = list(csv.DictReader(f))
    seen = set()
    result = defaultdict(list)
    for r in samples:
        if r["sample_id"] in seen or not r["sig_id"] or r["rna_plate"] in ("", "-666"):
            raise ValueError("Invalid individual record")
        seen.add(r["sample_id"])
        for field in ("profile_pass", "qc_pass"):
            if r[field] not in ("0", "1"):
                raise ValueError("Invalid quality flag")
            r[field] = int(r[field])
        r["dose"] = float(r["pert_dose"])
        if not 0 < r["dose"] <= 10:
            raise ValueError("Invalid level")
        result[r["key"]].append(r)
    return result


def index(rows):
    m = {r["key"]: r for r in rows}
    if len(rows) != len(m):
        raise ValueError("Repeated parent")
    return m


def detail(g):
    by_profile = defaultdict(set)
    passed = 0
    for t in g:
        plates = by_profile[t["sig_id"]]
        if t["qc_pass"]:
            passed += 1
            plates.add(t["rna_plate"])
    n = len(set().union(*by_profile.values()))
    m = min(map(len, by_profile.values()), default=0)
    return {
        "profiles": len(by_profile),
        "samples": len(g),
        "passed": passed,
        "passing_plates": n,
        "min_plates": m,
        "two_plates": int(n >= 2),
        "per_profile": int(m >= 2),
        "all_pass": int(n >= 2 and passed == len(g)),
    }


def level_stats(samples, source):
    grouped = defaultdict(list)
    for t in samples:
        if t["profile_pass"]:
            grouped[t["dose"]].append(t)
    if set(grouped) != {r["dose"] for r in source}:
        raise ValueError("Concentrations differ")
    out = {x: detail(g) for x, g in sorted(grouped.items())}
    if any(int(r["records"]) != out[r["dose"]]["profiles"] for r in source):
        raise ValueError("Profile count")
    return out


def separated(levels):
    return bool(levels) and 2 * min(levels) <= max(levels)


def bands(passed, ratio):
    """Example with the narrowest within-band ratios. Return no values for a miss."""
    bands = set()
    for (a, p1), (b, p2) in itertools.combinations(
        sorted({(x["dose"], x["rna_plate"]) for x in passed}), 2
    ):
        if p1 != p2 and b <= ratio * a:
            bands.add((a, b))
    valid = [
        (b / a + d / c, a, b, c, d)
        for (a, b), (c, d) in itertools.product(bands, repeat=2)
        if 2 * b <= c
    ]
    return min(valid)[1:] if valid else ()


def attempts(samples, ceiling, plan):
    inside = [x for x in samples if x["dose"] <= ceiling]
    failed = [x for x in inside if not x["profile_pass"]]
    good = [x for x in inside if x["qc_pass"]]
    all_bands = [x["dose"] for x in inside]
    band10, b125, b15 = (bands(good, tol) for tol in (1, 1.25, 1.5))
    attempted = separated(all_bands)
    one = separated([x["dose"] for x in good])
    if not attempted >= one >= bool(band10) or not bool(band10) <= bool(b125) <= bool(
        b15
    ):
        raise ValueError("Inconsistent recovery")
    wanted = [float(t) for t in plan["selected_missing_uM"].split("|")] if plan else []
    if any(t > ceiling for t in wanted):
        raise ValueError("Plan exceeds the blood estimate")
    quality = detail(failed)
    groups = defaultdict(set)
    for sample in failed:
        if sample["qc_pass"]:
            groups[sample["sig_id"]].add(sample["rna_plate"])
    n = sum(len(v) >= 2 for v in groups.values())
    return {
        "two_attempted": int(attempted),
        "one_plate_each": int(one),
        "two_plates_each": int(bool(band10)),
        "two_plates_within_1_25": int(bool(b125)),
        "two_plates_within_1_5": int(bool(b15)),
        "example_1_5_uM": "|".join(map(str, b15)),
        "profiles_in_range": len({x["sig_id"] for x in inside}),
        "failed_profiles": quality["profiles"],
        "failed_with_two_good_plates": n,
        "samples_in_failed_profiles": quality["samples"],
        "good_in_failed_profiles": quality["passed"],
        "failed_count_cv": sum(
            "count_cv" in t["failure_mode"] and not t["qc_pass"] for t in failed
        ),
        "well_at_request": sum(any(t["dose"] == v for t in good) for v in wanted),
        "well_near_request": sum(
            any(max(v, t["dose"]) <= 1.25 * min(v, t["dose"]) for t in good)
            for v in wanted
        ),
    }


def check_windows(source, left, right):
    observed = span(audit.windows(source), left, right)
    adj = span(audit.windows([dict(t, outcome=t["pg"]) for t in source]), left, right)
    if [x[0] for x in observed] != [x[0] for x in adj]:
        raise ValueError("Unequal levels")
    return [
        (d, h, l, result, p[-1])
        for (d, h, l, result), p in zip(observed, adj, strict=True)
    ]


def calls(steps, col):
    return " | ".join(sorted({x[col] for x in steps}))


def keeps_pair(rows, levels):
    use = {float(r[c]) for c in ("lower_uM", "higher_uM") for r in rows}
    stats = [levels[d] for d in sorted(use)]
    return {
        "original_levels": len(use),
        "fewest_passing_plates": min((x["passing_plates"] for x in stats), default=""),
        "levels_to_repeat": sum(not x["two_plates"] for x in stats),
        **{k: int(all(x[k] for x in stats)) if use else "" for k in FILTERS},
    }


def label(checked, same):
    if same:
        return "Same levels"
    if not checked:
        return "Needs more readings"
    if all(s[3] in (audit.RNA, audit.WARN) for s in checked):
        return "Other levels fell short"
    if any(s[3] in (audit.NO, audit.ONE) for s in checked):
        return "Needs more readings"
    return "Review changed result"


def fixed_exclusion(steps, lab):
    """Check whether at least one repeated gene reading rules out every original pair."""
    return int(
        bool(steps)
        and all(
            h is not None
            and l is not None
            and any(
                lab[t["dose"]]["two_plates"] and t["outcome"] == "fail" for t in (h, l)
            )
            for _, h, l, _, _ in steps
        )
    )


def review(samples, *, current=None, plans_file=None, evidence=BEFORE):
    products = audit.read(current or ROOT / "clinical_levels/current.csv")
    plans = index(audit.read(plans_file or ROOT / "common_levels/measurements.csv"))
    slots = index(audit.read(evidence / "slots.csv"))
    partial = index(audit.read(evidence / "partial.csv"))
    source = profiles()
    pairs = defaultdict(list)
    for p in audit.read(evidence / "pairs.csv"):
        pairs[p["key"]].append(p)
    if set(samples) != set(index(products)) or set(pairs) != {
        x["key"] for x in products if x["result"] != UNKNOWN
    }:
        raise ValueError("Listing changed")
    summary, levels, windows = [], [], []
    for r in products:
        k = r["key"]
        ident = {"name": r["name"], "key": k, "original": r["result"]}
        lab = level_stats(samples[k], source[k])
        for d, m in lab.items():
            levels.append({**ident, "level_uM": d, **m})
        a, b = r["free_peak_min_uM"], r["free_peak_max_uM"]
        checks = []
        old = []
        if a != "":
            a, b = float(a), float(b)
            old = check_windows(source[k], a, b)
            if set(calls(old, 3).split(" | ")) != set(r["test_result"].split(" | ")):
                raise ValueError("Original result changed")
            if k in pairs:
                for (d, h, l, c, p), f in zip(old, pairs[k], strict=True):
                    if (d, h["dose"], l["dose"], c, p) != (
                        float(f["boundary_uM"]),
                        float(f["higher_uM"]),
                        float(f["lower_uM"]),
                        f["result"],
                        f["profile_result"],
                    ):
                        raise ValueError("Original pair changed")
            checks = check_windows(
                [t for t in source[k] if lab[t["dose"]]["two_plates"]], a, b
            )
            for d, h, l, c, p in checks:
                windows.append(
                    {
                        **ident,
                        "peak_low_uM": a,
                        "peak_high_uM": b,
                        "boundary_uM": d,
                        "higher_uM": h["dose"] if h else "",
                        "lower_uM": l["dose"] if l else "",
                        "direct": c,
                        "particle_profile": p,
                    }
                )
        status = keeps_pair(pairs.get(k, []), lab)
        flag = label(checks, status["two_plates"]) if k in pairs else ""
        if flag == "Same levels" and checks != old:
            raise ValueError("Selected level changed")
        single = partial.get(k)
        state = lab[float(single["higher_uM"])] if single else {}
        plan = plans.get(k)
        is_open = r["result"] == UNKNOWN
        counts = (
            attempts(samples[k], a or 0, plan)
            if is_open and a != ""
            else dict.fromkeys(attempts([], 0, None), "")
        )
        summary.append(
            {
                **ident,
                "gap": r["gap"],
                "repeat_check": flag,
                **status,
                "fixed_repeated_miss": fixed_exclusion(old, lab) if k in pairs else "",
                "reselected_direct": calls(checks, 3),
                "reselected_particle": calls(checks, 4),
                "single_level": single["current"] if single else "",
                "single_passing_plates": state.get("passing_plates", ""),
                "single_all_pass": state.get("all_pass", ""),
                "single_per_profile": state.get("per_profile", ""),
                "planned_missing": plan["missing_gene_levels"] if plan else "",
                "rank_differences": int(
                    slots.get(k, {}).get("unresolved_differences", 0)
                ),
                **counts,
            }
        )
    return summary, levels, windows


def orders(summary):
    decisions = index(summary)
    choices = audit.read(BEFORE / "choices.csv")
    if any(decisions[x["key"]]["original"] != MISS for x in choices):
        raise ValueError("Not a fixed missed pair")
    result = []
    for prior in audit.read(BEFORE / "order.csv"):
        m = prior["method"]
        for rule in ("original", *FILTERS):
            use = [
                x for x in choices if rule == "original" or decisions[x["key"]][rule]
            ]
            row = {
                "method": m,
                "selection": rule,
                "pairs": len(use),
                "families": len({x["family"] for x in use}),
                "ties": "",
                "saved": "",
                "won_vs_lower": "",
                "lost_vs_lower": "",
                "status": prior["status"],
            }
            if row["status"] == "ok":
                if any(x[m] not in ("lower", "higher", "tie") for x in use):
                    raise ValueError("Invalid preference")
                diffs = [
                    int(x["higher_saved"]) - int(x["lower_saved"])
                    if x[m] == "higher"
                    else 0
                    for x in use
                ]
                row.update(
                    ties=sum(x[m] == "tie" for x in use),
                    saved=sum(int(x["lower_saved"]) for x in use) + sum(diffs),
                    won_vs_lower=diffs.count(1),
                    lost_vs_lower=diffs.count(-1),
                )
                if rule == "original" and (row["saved"], row["ties"], len(use)) != (
                    int(prior["second_saved"]),
                    int(prior["ties"]),
                    int(prior["pairs"]),
                ):
                    raise ValueError("Changed baseline")
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    samples = load()
    summary, levels, windows = review(samples)
    for name, rows in [
        ("quality.csv", summary),
        ("levels.csv", levels),
        ("windows.csv", windows),
        ("order.csv", orders(summary)),
    ]:
        put(name, rows, args.check)
    print(
        len(summary),
        len(levels),
        len(windows),
        Counter(r["repeat_check"] for r in summary),
    )


if __name__ == "__main__":
    main()
