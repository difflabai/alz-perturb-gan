"""Recheck unresolved concentration windows without imputing gene or growth measurements."""

import argparse
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "clinical_levels"))
import review

resolve = review.resolve
lab = review.audit
KINDS = {
    "estimate": "adult study",
    "direct": "measured free",
    "ceiling": "total upper bound",
}


def verify():
    for record in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, file = record.split()
        if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed inputs: {file}")


def index(path):
    records = lab.read(path)
    mapping = {r["key"]: r for r in records}
    if len(mapping) != len(records):
        raise ValueError(f"Duplicate {path}")
    return mapping


def convert(r, d):
    if r["name"] != d["name"] or r["key"] != d["key"]:
        raise ValueError("Changed compound")
    peak = float(r["peak"])
    mass = float(d["mw"])
    if not math.isfinite(peak) or not math.isfinite(mass) or min(peak, mass) <= 0:
        raise ValueError("Invalid level")
    if not r["url"].startswith("https://") or not r["summary"]:
        raise ValueError("Missing source")
    if r["participants"] and int(r["participants"]) <= 0:
        raise ValueError("Check participant count")
    total = (
        peak
        * {
            "ng/mL": 1 / mass,
            "pg/mL": 0.001 / mass,
            "ug/mL": 1000 / mass,
            "uM": 1,
            "nM": 0.001,
        }[r["units"]]
    )
    direct = r.get("free_measured_uM")
    kind = d["basis"]
    if kind == "direct":
        low = high = float(direct) / total
        if d["free_low"] or d["free_high"]:
            raise ValueError("Double correction")
    else:
        if direct:
            raise ValueError("Unexpected measured free")
        low, high = float(d["free_low"]), float(d["free_high"])
    if not 0 <= low <= high <= 1:
        raise ValueError("Invalid fraction")
    if kind == "ceiling":
        if d["binding_source"] or d["second_binding_source"] or (low, high) != (0, 1):
            raise ValueError("A total cannot supply a free level")
    elif not d["binding_source"].startswith("https://"):
        raise ValueError("Missing binding evidence")
    return total, (KINDS[kind], r["source_id"], low * total, high * total, True)


def inputs(chemistry):
    previous = index(BASE / "common_levels" / "current.csv")
    pending = {k: v for k, v in previous.items() if v["gap"] == "blood"}
    roster = index(HERE / "roster.csv")
    binding = index(HERE / "binding.csv")
    for obs in lab.read(HERE / "plasma.csv"):
        d = binding[obs["key"]]
        match = d["inchikey"] == obs["source_structure"]
        if match != bool(int(obs["exact"])) or d["name"] != obs["name"]:
            raise ValueError("Incorrect binding identity")
        if match and not float(d["free_low"]) <= float(obs["fraction_free"]) <= float(
            d["free_high"]
        ):
            raise ValueError("Binding outside limits")
    cohort = resolve.inputs()[0]
    if not pending.keys() <= roster.keys() or not binding.keys() <= roster.keys():
        raise ValueError("Outside roster")
    for k in pending:
        if (
            previous[k]["result"] != resolve.UNKNOWN
            or previous[k]["reference"] != "none"
        ):
            raise ValueError("Existing decision")
        if not all(cohort[k][c] == roster[k][c] for c in ("inchikey", "name")):
            raise ValueError("Changed identity")
    products = defaultdict(list)
    for row in lab.read(BASE / "extended" / "products.csv"):
        for route in row["route"].split("|"):
            if row["country"] in ("CA", "US"):
                products[row["key"], route].append(row)
    for k, d in binding.items():
        if not all(d[c] == roster[k][c] for c in ("name", "inchikey")):
            raise ValueError("Changed parent")
        if chemistry:
            from rdkit import Chem
            from rdkit.Chem import Descriptors

            mol = Chem.MolFromSmiles(d["canonicalSmiles"])
            if (
                Chem.MolToInchiKey(mol) != d["inchikey"]
                or abs(Descriptors.MolWt(mol) - float(d["mw"])) > 0.0001
            ):
                raise ValueError("Structure or mass mismatch")
    groups = defaultdict(list)
    u = set()
    coverage = set()
    for r in lab.read(HERE / "registry.csv") + lab.read(HERE / "literature.csv"):
        if r["source_id"] in u:
            raise ValueError("Repeated record")
        u.add(r["source_id"])
        k = r["key"]
        coverage.add(k)
        total, ref = convert(r, binding[k])
        if k not in pending:
            continue
        candidates = [
            v
            for v in products[k, r["route"]]
            if v["ingredient"].startswith(r["name"].upper())
        ]
        if not candidates:
            raise ValueError("Check ingredient and route " + r["name"])
        product = min(
            candidates,
            key=lambda v: (len(v["ingredient"]), v["country"], v["example_id"]),
        )
        groups[k].append((total, ref, r, product))
    if coverage != binding.keys():
        raise ValueError("Unused sources")
    return pending, groups


def required(steps):
    first = next((x[0] for x in steps if x[1]), None)
    pair = next((x[0] for x in steps if x[2]), None)
    if not first:
        raise ValueError("Missing data")
    return first, pair


def coverage(sources, first, pair):
    for total, (kind, label, lo, hi, _), r, p in sources:
        yield {
            "name": r["name"],
            "key": r["key"],
            "source_id": label,
            "route": r["route"],
            "country": p["country"],
            "ingredient": p["ingredient"],
            "product_example": p["example_id"],
            "basis": kind,
            "total_uM": total,
            "free_min_uM": lo,
            "free_max_uM": hi,
            "first_test_uM": first,
            "first_pair_uM": pair or "",
            "fraction_for_one": first / total,
            "fraction_for_pair": pair / total if pair else "",
            "pair_above_total": int(pair > total) if pair else "",
            "url": r["url"],
        }


def spanrefs(refs):
    kinds = {r[0] for r in refs}
    if len(kinds) != 1:
        raise ValueError("Inconsistent bounds")
    return (
        refs[0][0],
        "across studies",
        min(r[2] for r in refs),
        max(r[3] for r in refs),
        True,
    )


def calls(rows, field="result"):
    return review.join(r[field] for r in rows)


def check(data, ident, refs, plates):
    ref = spanrefs(refs)
    kind, _, lo, hi, _ = ref
    steps, records, stress = review.trials(data, ident, [ref])
    first, pair = required(steps)
    labels = {r["result"] for r in records}
    pg = {r["pg_result"] for r in records}
    result = resolve.UNKNOWN
    if (labels | pg) - (resolve.FAIL | {lab.NO, lab.ONE}):
        raise ValueError(f"New result needs review {ident}")
    if labels <= resolve.FAIL and kind != KINDS["ceiling"]:
        result = resolve.MISS
        priority = "assessed"
    elif first > hi:
        priority = "all readings above range"
    elif pair and pair <= hi:
        priority = "uncertain coverage"
    elif sum(r["dose"] <= hi for r in data) == 1 and first <= lo:
        priority = "one reading throughout range"
    else:
        priority = "no pair within range"
    paired = [s for s in records if s["low"]]
    used = sorted({v[t] for v in paired for t in ["low", "high"]})
    kept = [v for v in data if plates[v["dose"]] >= 2]
    _, rerun, _ = review.trials(kept, ident, [ref])
    repeat = ""
    if result == resolve.MISS:
        if all(plates[x] >= 2 for x in used):
            repeat = "Same levels"
        elif {v["result"] for v in rerun} <= resolve.FAIL:
            repeat = "Other levels fell short"
        else:
            repeat = "Needs more readings"
    nmin = sum(x["dose"] <= lo for x in data)
    nmax = sum(x["dose"] <= hi for x in data)
    update = {
        **ident,
        "result": result,
        "source": kind,
        "peak_min": lo,
        "peak_max": hi,
        "levels_in_range": nmin if nmin == nmax else "",
        "possible_results": calls(records),
        "pg_possible_results": calls(records, "pg_result"),
        "priority": priority,
        "lowest": first,
        "first_possible_pair": pair or "",
        "levels_at_min": nmin,
        "levels_at_max": nmax,
        "stress_results": calls(stress),
        "stress_pg": calls(stress, "pg_result"),
        "repeat_check": repeat,
        "fewest_passing_plates": min((plates[x] for x in used), default=""),
        "repeat_result": calls(rerun),
        "sources": "|".join(z[1] for z in refs),
    }
    individual = review.trials(data, ident, refs)[1]
    scenarios = []
    for mode, group in (
        ("source", individual),
        ("continuous", records),
        ("half to double", stress),
        ("two plates", rerun),
    ):
        for row in group:
            scenarios.append(
                dict(
                    mode=mode,
                    **row,
                    lower_plates=plates[row["low"]] if row["low"] else "",
                    higher_plates=plates[row["high"]] if row["high"] else "",
                )
            )
    if any(r[1] == "CL1.1" for r in refs):
        # The clinical paper reports participant extremes around its median.
        # This range describes seven people, not the precision of the median.
        f = lo / 1.5
        if not math.isclose(f, 0.53):
            raise ValueError("Check binding")
        _, tails, _ = review.trials(
            data, ident, [(kind, "CL1.1", 0.42 * f, 3.2 * f, False)]
        )
        for item in tails:
            scenarios.append(
                dict(
                    mode="observed participant range",
                    **item,
                    lower_plates=plates.get(item["low"], ""),
                    higher_plates=plates.get(item["high"], ""),
                )
            )
    return update, scenarios


def build(chemistry=False):
    pending, groups = inputs(chemistry)
    measurements = resolve.profiles()
    quality = defaultdict(dict)
    for v in lab.read(BASE / "quality" / "levels.csv"):
        if int(v["two_plates"]) != int(int(v["passing_plates"]) >= 2):
            raise ValueError("Plate count changed")
        quality[v["key"]][float(v["level_uM"])] = int(v["passing_plates"])
    summary = []
    bounds = []
    windows = []
    inventory = []
    for k, r in sorted(pending.items(), key=lambda v: v[1]["name"]):
        ident = {"name": r["name"], "key": k}
        data = measurements[k]
        first, pair = required(lab.windows(data))
        status = "need peak" if pair else "need peak and levels"
        if k in groups:
            sources = groups[k]
            if {m["dose"] for m in data} != set(quality[k]):
                raise ValueError("Unmatched plate data")
            bounds.extend(coverage(sources, first, pair))
            result, records = check(data, ident, [s[1] for s in sources], quality[k])
            windows.extend(records)
            summary.append(result)
            status = result["priority"]
        inventory.append(
            dict(
                **ident,
                measurements=len(data),
                first_test_uM=first,
                first_pair_uM=pair or "",
                new_summaries=len(groups.get(k, [])),
                status=status,
            )
        )
    return {
        "inventory.csv": lab.dump(inventory),
        "updates.csv": lab.dump(summary),
        "thresholds.csv": lab.dump(bounds),
        "windows.csv": lab.dump(windows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--chemistry", action="store_true")
    opts = parser.parse_args()
    if opts.check:
        verify()
    for name, out in build(opts.chemistry).items():
        path = HERE / name
        if opts.check:
            if path.read_text() != out:
                raise ValueError(name)
        else:
            path.write_text(out)
    rows = lab.read(HERE / "updates.csv")
    print(len(rows), Counter(r["priority"] for r in rows))
    print(
        [
            (r["name"], r["possible_results"], r["repeat_check"], r["stress_results"])
            for r in rows
            if r["result"] == resolve.MISS
        ]
    )
