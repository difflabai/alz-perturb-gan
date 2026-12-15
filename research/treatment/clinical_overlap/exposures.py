"""Audit two independent peak records and one large discrepancy with human data."""

import argparse
import json
import sys
from collections import defaultdict

from mapping import ROOT, STUDY, read, write

sys.path.insert(0, str(ROOT / "coverage"))
import audit


def doses():
    results = defaultdict(list)
    signals = {
        (r["key"], float(r["pert_dose"])): float(r["separate"])
        for r in read(ROOT / "extended/signals.csv.gz")
    }
    cutoff = json.loads((ROOT / "extended/summary.json").read_text())["threshold"]
    for r in read(ROOT / "extended/concentrations.csv.gz"):
        d = float(r["pert_dose"])
        results[r["key"]].append(
            {
                **r,
                "dose": d,
                "pg": "pass" if signals[(r["key"], d)] > cutoff else "fail",
            }
        )
    return results


def compare(points):
    drugs = {r["key"]: r for r in read(ROOT / "common_levels/current.csv")}
    prior = {r["key"]: r for r in read(ROOT / "extended/results.csv")}
    for r in read(ROOT / "extended/enrolled.csv"):
        k = r["key"]
        if k not in drugs or not (r["peak_1"] and r["peak_2"]):
            continue
        a, b = float(r["peak_1"]), float(r["peak_2"])
        assert drugs[k]["reference"] == "first reference"
        rec = {
            "key": k,
            "name": r["name"],
            "primary": a,
            "alternative": b,
            "factor": max(a / b, b / a),
        }
        gates = []
        for m in ["outcome", "pg"]:
            steps = audit.windows([dict(v, outcome=v[m]) for v in points[k]])
            for j, c in enumerate([a, b], 1):
                _, hi, lo, call = audit.lookup(steps, c)
                if m == "outcome":
                    assert call == prior[k]["result_" + str(j)]
                    for label, v in [("high", hi), ("low", lo)]:
                        assert (v["dose"] if v else None) == (
                            float(r[label + "_" + str(j)])
                            if r[label + "_" + str(j)]
                            else None
                        )
                        rec[label + "_" + str(j)] = v["dose"] if v else ""
                    gates.append(bool(lo))
                rec[m + "_" + str(j)] = call
            rec[m + "_between"] = "|".join(
                sorted(
                    {
                        s[-1]
                        for s in [
                            audit.lookup(steps, min(a, b)),
                            *[w for w in steps if min(a, b) < w[0] <= max(a, b)],
                        ]
                    }
                )
            )
        rec["pair_at"] = (
            "both"
            if all(gates)
            else "first"
            if gates[0]
            else "second"
            if gates[1]
            else "neither"
        )
        yield rec


def myeloma(points):
    # POMALYST prescribing information, clinical pharmacology section 12.3.
    k = "CHEMBL43452"
    (drug,) = [r for r in read(ROOT / "extended/enrolled.csv") if r["key"] == k]
    assert (
        drug["inchikey"] == "UVSMNLNDYGZFPF-UHFFFAOYSA-N"
        and float(drug["total_1"]) == 103
    )
    mw = 273.248
    cases = [("Original reference", float(drug["peak_1"]), float(drug["peak_1"]))]
    for pop, peak in [("Multiple myeloma", 75.0), ("Kaposi sarcoma", 53.1)]:
        cases.append((pop, peak / mw * 0.56, peak / mw * 0.88))
    for name, low, high in cases:
        for field in ["outcome", "pg"]:
            steps = audit.windows([dict(v, outcome=v[field]) for v in points[k]])
            for _, a, b, call in [
                audit.lookup(steps, low),
                *[s for s in steps if low < s[0] <= high],
            ]:
                yield {
                    "key": k,
                    "source": name,
                    "peak_low": low,
                    "peak_high": high,
                    "pattern": field,
                    "high": a["dose"],
                    "low": b["dose"],
                    "result": call,
                }


def run(check):
    data = doses()
    write("alternatives.csv", compare(data), check)
    if STUDY != "alz":
        write("pomalidomide.csv", myeloma(data), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
