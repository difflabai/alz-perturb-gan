"""Evaluate a deliberately simple dilution model against unrelated measured media."""

import argparse
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from limits import HERE, ROOT, audit, index, save, verify

FBS = {
    "Huchthausen et al., 2020 (ARE) [24]": 0.10,
    "Huchthausen et al., 2020 (PPAR) [24]": 0.02,
    "Blanchette et al., 2019 [29]": 0.05,
    "Nicol et al., 2024 (HepG2) [27]": 0.097,
    "Nicol et al., 2024 (HepRG) [27]": 0,
    "Nicol et al., 2024 (MCF7) [27]": 0.101,
}


def collect():
    # One shared validation panel. A medicine used in several projects counts once.
    result = {}
    for study, var in [("copd", "LUNG"), ("osteo", "BONE"), ("alz", "NEURON")]:
        root = Path(os.environ[var]) / "research/treatment"
        cohort = {r["key"]: r for r in audit.read(root / "extended/enrolled.csv")}
        exact = {
            r["key"]: r
            for r in audit.read(root / "bounds/identity.csv")
            if r["accept"] == "True"
        }
        for r in audit.read(root / "common_levels/media.csv"):
            k = r["key"]
            parent = cohort[k]
            if r["inchikey"] != parent["inchikey"] or r["name"] != parent["name"]:
                raise ValueError("Identity")
            if parent["peak_1"]:
                tag = "first reference"
                p = float(parent["peak_1"]) / float(parent["total_1"])
            else:
                tag = "full identity"
                p = (100 - float(exact[k]["ppb"])) / 100
            i = int(r["source_row"])
            item = dict(r, study=study, reference=tag, free_blood=p)
            prev = result.setdefault(i, item)
            if prev != dict(item, study=prev["study"]):
                raise ValueError(f"Duplicate observation {i}")
    return [result[i] for i in sorted(result)]


def correct(b, d):
    if not 0 < b <= 1 or not 0 <= d <= 1:
        raise ValueError("Invalid fraction")
    return b / (b + d * (1 - b))


def held_out(rows, r):
    other = defaultdict(list)
    for item in rows:
        if r["key"] != item["key"] and r["matrix"] == item["matrix"]:
            other[item["key"]].append(float(item["available"]))
    return median(median(vals) for vals in other.values())


def evidence():
    measurements = audit.read(HERE / "matrices.csv")
    byrow = {r["source_row"]: r for r in measurements}
    if len(byrow) != len(measurements):
        raise ValueError("One measurement per row")
    allkeys = {r["key"]: r["inchikey"] for r in measurements}
    co, latest, refs = index()
    for m in audit.read(ROOT / "common_levels/media.csv"):
        p = byrow[m["source_row"]]
        if any(p[c] != m[c] for c in m):
            raise ValueError("Mismatch in reported matrix")
        k = p["key"]
        found = [v for v in refs[k] if v.active]
        if (
            co[k]["inchikey"] != p["inchikey"]
            or latest[k]["reference"] != p["reference"]
            or len(found) != 1
            or not math.isclose(
                found[0].free_high / found[0].total_high,
                float(p["free_blood"]),
                rel_tol=1e-9,
            )
        ):
            raise ValueError("Mismatched blood estimate")
    records = defaultdict(list)
    for r in audit.read(HERE / "human.csv"):
        if r["inchikey"] != allkeys[r["key"]]:
            raise ValueError("Wrong parent")
        # Exclude a specific enantiomer assigned the unspecific compound's SMILES.
        if r["compound"] == "Warfarin, S-":
            continue
        records[r["key"]].append(float(r["free_human"]))
    return measurements, records


PREDICTIONS = ["all_free", "blood", "dilution", "other_drugs"]


def benchmark():
    measurements, records = evidence()
    rows = []
    summary = []
    for group in ["human studies", "screen estimates", "screen matched subset"]:
        sample = [
            r
            for r in measurements
            if r["key"] in records or group == "screen estimates"
        ]
        detail = []
        for r in sample:
            d = FBS[r["matrix"]]
            k = r["key"]
            b = (
                median(records[k])
                if group == "human studies"
                else float(r["free_blood"])
            )
            measured = float(r["available"])
            if not 0 < measured <= 1:
                raise ValueError("Invalid observed ratio")
            pred = {
                "all_free": 1,
                "blood": b,
                "dilution": correct(b, d),
                "other_drugs": held_out(sample, r),
            }
            item = {
                "source": group,
                "name": r["name"],
                "key": k,
                "row": r["source_row"],
                "matrix": r["matrix"],
                "serum": d,
                "observed": measured,
                "below_blood": int(measured < b),
                **pred,
                **{
                    m + "_error": math.log2(value / measured)
                    for m, value in pred.items()
                },
            }
            detail.append(item)
        rows += detail
        for method in PREDICTIONS:
            errors = defaultdict(list)
            for item in detail:
                errors[item["key"]].append(item[method + "_error"])
            mae = mean(mean(map(abs, block)) for block in errors.values())
            summary.append(
                {
                    "source": group,
                    "method": method,
                    "medicines": len(errors),
                    "observations": len(detail),
                    "below_blood": sum(v["below_blood"] for v in detail),
                    "drugs_below_blood": len(
                        {v["key"] for v in detail if v["below_blood"]}
                    ),
                    "mean_absolute_log2_error": mae,
                    "typical_factor": 2**mae,
                    "mean_signed_log2_error": mean(mean(x) for x in errors.values()),
                    "within_twofold": mean(
                        mean(int(abs(v) <= 1) for v in x) for x in errors.values()
                    ),
                }
            )
    return rows, summary


def run(check, rebuild=False):
    if rebuild:
        save("matrices.csv", collect(), check)
    verify()
    details, summary = benchmark()
    save("errors.csv", details, check)
    save("benchmark.csv", summary, check)
    for r in summary:
        print(
            r["source"],
            r["medicines"],
            r["observations"],
            r["below_blood"],
            r["method"],
            round(r["typical_factor"], 3),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.check, args.collect)
