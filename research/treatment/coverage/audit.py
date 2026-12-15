"""Enumerate all exposure windows without imputing any lab measurements."""

import argparse
import csv
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "repurpose"
PASS = "both clear"
RNA = "RNA miss"
WARN = "growth warning"
GAP = "growth missing"
NO = "no level"
ONE = "one level"
UNRESOLVED = {NO, ONE, "no peak", GAP, "incomplete"}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dump(rows, header=None):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=header or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def decide(high, low):
    if high is None:
        return NO
    if low is None:
        return ONE
    calls = {high["outcome"], low["outcome"]}
    if "unknown" in calls:
        return "incomplete"
    if "fail" in calls:
        return RNA
    growth = {high["growth"], low["growth"]}
    if "warning" in growth:
        return WARN
    if "unknown" in growth:
        return GAP
    return PASS


def windows(measured):
    # Each row applies from this measured concentration to just below the next one.
    steps = [(0, None, None, NO)]
    if len({r["dose"] for r in measured}) != len(measured):
        raise ValueError("Repeated concentration")
    for h in sorted(measured, key=lambda r: r["dose"]):
        if not math.isfinite(h["dose"]) or h["dose"] <= 0:
            raise ValueError("Invalid concentration")
        low = next((v for y, v, _, _ in reversed(steps) if 2 * y <= h["dose"]), None)
        steps.append((h["dose"], h, low, decide(h, low)))
    return steps


def lookup(steps, peak):
    if not math.isfinite(peak) or peak < 0:
        raise ValueError("Invalid peak")
    return next(item for item in reversed(steps) if item[0] <= peak)


def requirement(drug, steps):
    old = drug["exposure"]
    if old == "no peak":
        calls = {step[-1] for step in steps}
        for key, label in [
            (PASS, "peak could complete both checks"),
            (GAP, "peak and growth data needed"),
            (WARN, "growth warning at every gene match"),
            ("incomplete", "incomplete reading"),
            (RNA, "no eligible pair meets gene target"),
        ]:
            if key in calls:
                return label
        return "need peak and more lab levels"
    if old == NO:
        return "need two lower readings"
    if old == ONE:
        _, high, _, _ = lookup(steps, float(drug["unbound"]))
        if high["outcome"] == "fail":
            return "one in-range level missed"
        return "one in-range level, need another"
    if old in UNRESOLVED:
        return "additional measurements needed"
    return "already assessed"


def pair_fields(step):
    _, high, low, call = step
    return {
        "higher": high["pert_dose"] if high else "",
        "lower": low["pert_dose"] if low else "",
        "result": call,
    }


def build():
    ref = read(HERE / "reference.csv")
    secondary = {r["key"]: r for r in ref}
    if len(secondary) != len(ref):
        raise ValueError("Ambiguous exposure")
    drugs = {r["key"]: r for r in read(OLD / "assays.csv") if r["role"] == "listed"}
    if not secondary.keys() <= drugs.keys():
        raise ValueError("Out of panel")
    measured = defaultdict(list)
    for r in read(OLD / "concentrations.csv"):
        key = r["key"]
        if key not in drugs:
            continue
        if r["outcome"] not in {"pass", "fail", "unknown"} or r["growth"] not in {
            "clear",
            "warning",
            "unknown",
        }:
            raise ValueError(key)
        if r["score"] and (float(r["score"]) > float(drugs[key]["threshold"])) != (
            r["outcome"] == "pass"
        ):
            raise ValueError("Threshold")
        measured[key].append(dict(r, dose=float(r["pert_dose"])))
    report = []
    all_intervals = []
    ratios = []
    for key, drug in drugs.items():
        steps = windows(measured[key])
        if len(steps) < 2:
            raise ValueError(key)
        old = drug["exposure"]
        row = {
            "key": key,
            "name": drug["name"],
            "original": old,
            "missing_evidence": requirement(drug, steps),
            "levels": len(steps) - 1,
            "original_peak": drug["unbound"],
        }
        if drug["unbound"]:
            point = lookup(steps, float(drug["unbound"]))
            restored = pair_fields(point)
            for f, col in [
                ("result", "exposure"),
                ("lower", "low_pert_dose"),
                ("higher", "high_pert_dose"),
            ]:
                if restored[f] != drug[col]:
                    raise ValueError(f"Replay error for {key} in {col}")
        elif old != "no peak":
            raise ValueError(key)
        else:
            for i, step in enumerate(steps):
                right = steps[i + 1][1]["pert_dose"] if i + 1 < len(steps) else ""
                _, h, l, _ = step
                all_intervals.append(
                    dict(
                        key=key,
                        name=drug["name"],
                        start_inclusive=h["pert_dose"] if h else "0",
                        stop_exclusive=right,
                        **pair_fields(step),
                        high_gene=h["outcome"] if h else "",
                        low_gene=l["outcome"] if l else "",
                        high_growth=h["growth"] if h else "",
                        low_growth=l["growth"] if l else "",
                    )
                )
        record = secondary.get(key)
        if record and record["full_key"] != drug["inchikey"]:
            raise ValueError("Structure mismatch")
        free = record["free_uM"] if record else ""
        row.update(
            second_peak=free,
            second_higher="",
            second_lower="",
            second_result="",
            fold_difference="",
        )
        if free:
            if not 0 < float(free) <= float(record["total_uM"]):
                raise ValueError("Reference bounds")
            for name, value in pair_fields(lookup(steps, float(free))).items():
                row["second_" + name] = value
            if drug["unbound"]:
                factor = float(free) / float(drug["unbound"])
                ratios.append(max(factor, 1 / factor))
                row["fold_difference"] = format(ratios[-1], ".7g")
        report.append(row)
    subset = [r for r in report if r["original"] == "no peak" and r["second_peak"]]
    stats = {
        "reviewed": len(drugs),
        "original": Counter(r["original"] for r in report),
        "needs": Counter(r["missing_evidence"] for r in report),
        "additional_peaks": len(subset),
        "second_results": Counter(r["second_result"] for r in subset),
        "second_sensitivity": Counter(
            r["second_result"]
            for r in report
            if r["original"] in [NO, ONE] and r["second_peak"]
        ),
        "known_replayed": sum(bool(r["original_peak"]) for r in report),
        "overlap": len(ratios),
        "median_fold": round(statistics.median(ratios), 3),
        "over_tenfold": sum(v > 10 for v in ratios),
    }
    return {
        "audit.csv": dump(report),
        "intervals.csv": dump(all_intervals),
        "summary.json": json.dumps(stats, sort_keys=True, indent=2) + "\n",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    for name, contents in build().items():
        if check:
            if (HERE / name).read_text() != contents:
                raise ValueError(f"Stale {name}")
        else:
            (HERE / name).write_text(contents)
