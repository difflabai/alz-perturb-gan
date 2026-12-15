"""Identify every non-panel compound with a conditional two-level signal."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "extended"
SCALES = {"µg/mL": 1000, "ng/mL": 1, "pg/mL": 0.001}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total(row):
    if not row["reported_peak"]:
        if row["units"] or row["kind"] or row["free_fraction"]:
            raise ValueError("Missing peak")
        return None
    x = float(row["reported_peak"])
    if row["units"] != "µM":
        x *= SCALES[row["units"]] / float(row["parent_mass_g_mol"])
    if not math.isfinite(x) or x <= 0:
        raise ValueError("Invalid exposure")
    return x


def compare(row, start, end):
    """The interval is half open. Neither a total nor a bound is a free level."""
    if not (math.isfinite(start) and 0 < start < end):
        raise ValueError("Interval")
    peak = total(row)
    free = row["free_fraction"]
    check = {
        "total_uM": peak,
        "min_free_fraction": None,
        "until_free_fraction": None,
        "free_scenario_uM": None,
        "exposure": "unresolved",
    }
    if peak is None:
        return check
    check.update(
        min_free_fraction=start / peak,
        until_free_fraction=end / peak if math.isfinite(end) else None,
    )
    if row["kind"] == "":
        if free:
            raise ValueError("Missing basis")
        if peak < start:
            check["exposure"] = "total below"
        return check
    if not 0 < float(free) <= 1:
        raise ValueError("Invalid fraction")
    x = peak * float(free)
    check["free_scenario_uM"] = x
    if row["kind"] == "upper":
        check["exposure"] = (
            "bound below" if x <= start or peak < start else "unresolved"
        )
    elif row["kind"] == "estimate":
        check["exposure"] = (
            "estimate below"
            if x < start
            else ("estimate above" if x >= end else "estimate overlaps")
        )
    else:
        raise ValueError("Unknown basis")
    return check


def rows():
    meta = json.loads((RAW / "summary.json").read_text())
    disease = meta["study"]
    limit = meta["threshold"]
    enrolled = {
        v["key"]: v
        for v in read(RAW / "enrolled.csv")
        if v["group"] in ("other", "history")
    }
    refs = read(HERE / "sources.csv")
    by_key = {v["key"]: v for v in refs}
    if len(by_key) != len(refs):
        raise ValueError("Repeated entry")
    for k, r in by_key.items():
        if enrolled[k]["inchikey"] != r["inchikey"]:
            raise ValueError("Identity mismatch")
    profiles = defaultdict(list)
    for r in read(RAW / "concentrations.csv.gz"):
        if r["key"] in enrolled:
            profiles[r["key"]].append(r)
    if set(profiles) != set(enrolled):
        raise ValueError("Incomplete roster")
    signals = {
        (r["key"], float(r["pert_dose"])): r for r in read(RAW / "signals.csv.gz")
    }
    results = []
    for k, levels in sorted(profiles.items()):
        levels.sort(key=lambda t: float(t["pert_dose"]))
        for i, high in enumerate(levels):
            h = float(high["pert_dose"])
            lower = [r for r in levels[:i] if 2 * float(r["pert_dose"]) <= h]
            if not lower:
                continue
            pair = [high, lower[-1]]
            if any(r["growth"] != "clear" or r["outcome"] != "pass" for r in pair):
                continue
            low = float(pair[1]["pert_dose"])
            stop = (
                float(levels[i + 1]["pert_dose"]) if i + 1 < len(levels) else math.inf
            )
            info = [signals[k, d] for d in (h, low)]
            if any(
                not math.isclose(float(s["direct"]), float(t["score"]), abs_tol=1e-10)
                or float(s["direct"]) <= limit
                for s, t in zip(info, pair)
            ):
                raise ValueError("Score")
            pg_ok = all(float(s["separate"]) > limit for s in info)
            reference = None
            if disease == "copd":
                reference = all(
                    int(s["positive"]) >= 5 and float(s["median"]) > 0.05 for s in info
                )
            if disease == "osteo":
                reference = all(float(s["external"]) > 0.05 for s in info)
            consistent = all(int(t["passing"]) == int(t["records"]) for t in pair)
            distinct = len({float(t["anchor"]) for t in pair}) == 2
            out = {
                "key": k,
                "name": enrolled[k]["name"],
                "higher_uM": h,
                "lower_uM": low,
                "until_uM": stop if math.isfinite(stop) else None,
                "gene_cutoff": limit,
                "pg_both": pg_ok,
                "separate_reference": reference,
                "all_profiles": consistent,
                "distinct_growth": distinct,
                "replicated_both": all(int(t["records"]) >= 2 for t in pair),
            }
            for label, record, z in zip(("higher", "lower"), pair, info):
                out.update(
                    {
                        label + "_" + f: record[f]
                        for f in (
                            "records",
                            "passing",
                            "score",
                            "anchor",
                            "panel",
                            "A549",
                        )
                    }
                )
                out.update(
                    {
                        label + "_" + f: z.get(f)
                        for f in ("separate", "positive", "median", "external")
                    }
                )
            out.update(compare(by_key[k], h, stop))
            results.append(out)
    found = {(t["key"], t["higher_uM"], t["lower_uM"], t["until_uM"]) for t in results}
    previous = {
        (
            t["key"],
            float(t["min_inclusive"]),
            float(t["low"]),
            float(t["max_exclusive"]) if t["max_exclusive"] else None,
        )
        for t in read(RAW / "windows.csv")
        if t["key"] in enrolled and t["result"] == "both clear"
    }
    if found != previous or {r[0] for r in found} != set(by_key):
        raise ValueError("Window or source coverage")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    out = rows()
    path = HERE / "review.csv"
    if args.check:
        if read(path) != [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in out
        ]:
            raise ValueError("Stale review")
    else:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(out)
    print(len(out), "windows for", len({r["key"] for r in out}), "structures")


if __name__ == "__main__":
    main()
