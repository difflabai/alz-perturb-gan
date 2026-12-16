"""Find source records worth reading, without treating a catalogue value as evidence."""

import argparse
import math
from collections import Counter, defaultdict

from common import before, lab, load, old, save, states, windows

MOLAR = {"μM": 1, "nM": 0.001, "pmol/mL": 0.001}
MASS = {
    "mg/L": 1000,
    "μg/mL": 1000,
    "μg/L": 1,
    "ng/mL": 1,
    "pg/mL": 0.001,
    "ng/L": 0.001,
}


def screening(r):
    if not int(r["exact"]):
        return "check identity"
    if r["age"] != "ADULT":
        return "check age"
    if r["matrix"] not in ("PLASMA", "SERUM"):
        return "another sample"
    if not int(r["listed_route"]):
        return "check route"
    if not r["value"]:
        return "no peak"
    if r["units"] not in MOLAR | MASS:
        return "other units"
    if lab.numeric(r["value"]) <= 0:
        return "nonpositive"
    return "read source"


def convert(r):
    if screening(r) != "read source":
        raise ValueError("ineligible record")
    n = lab.positive(r["value"])
    u = r["units"]
    return n * MOLAR[u] if u in MOLAR else n * MASS[u] / lab.positive(r["mass"])


def fractions(current):
    evidence = defaultdict(list)

    def add(k, *v):
        for n in v:
            if not math.isfinite(n) or not 0 <= n <= 1:
                raise ValueError("binding")
            evidence[k].append(n)

    for k, r in old.enrolled().items():
        for j in ("1", "2"):
            if r["peak_" + j] and r["total_" + j] and float(r["total_" + j]) > 0:
                add(k, float(r["peak_" + j]) / float(r["total_" + j]))
    for r in lab.read("bounds/identity.csv"):
        if r["accept"] == "True":
            add(r["key"], float(r["peak"]) / float(r["total_uM"]))
    for r in lab.read("bounds/products.csv"):
        if r["status"] == "accept":
            add(r["key"], 1 - float(r["binding_upper"]), 1 - float(r["binding_lower"]))
    for r in lab.read("bounds/clinical.csv"):
        if r["active"] == "True":
            add(
                r["key"],
                (100 - float(r["ppb_upper_pct"])) / 100,
                (100 - float(r["ppb_lower_pct"])) / 100,
            )
    for f in (
        "clinical_levels/sources.csv",
        "exposure_gaps/binding.csv",
        "plasma_review/binding.csv",
    ):
        for r in lab.read(f):
            if r["basis"] == "estimate" and r.get("action", "new") in (
                "new",
                "binding",
            ):
                add(r["key"], float(r["free_low"]), float(r["free_high"]))
    for k, r in current.items():
        if (
            r["gap"]
            and r["gap"] not in ("material", "blood")
            and r["reference"] != "total upper bound"
            and not evidence.get(k)
        ):
            raise ValueError("missing original fractions " + r["name"])
    return {k: (min(v), max(v)) for k, v in evidence.items()}


def describe(doses, low, high, prefix):
    seq = list(states(doses, low, high))
    return {
        prefix + "some_pair": int(any(t["low_uM"] for t in seq)),
        prefix + "always_pair": int(all(t["low_uM"] for t in seq)),
        **{prefix + v: old.span(seq, v) for v in windows.VIEWS},
    }


def run(check):
    current = before()
    fr = fractions(current)
    levels = lab.load()[2]
    leads = load("leads.csv")
    lab.index(leads, "key", "id")
    by = lab.grouped(leads)
    selected = []
    status = []
    for k, t in current.items():
        if not t["gap"] or t["gap"] == "material":
            continue
        doses = levels["profile", k]
        first = min((a.dose for a, b in windows.points(doses)), default=None)
        if not doses:
            raise ValueError("no material")
        ident = {"name": t["name"], "key": k, "gap": t["gap"]}
        flags = Counter(screening(r) for r in by[k])
        eligible = [r for r in by[k] if screening(r) == "read source"]
        if any(r["name"] != t["name"] or r["gap"] != t["gap"] for r in by[k]):
            raise ValueError("drug list changed")
        if t["gap"] == "blood" and k in fr:
            raise ValueError("check binding for " + t["name"])
        f = fr.get(k)
        summaries = []
        for r in eligible:
            total = convert(r)
            lo, hi = (total * f[0], total * f[1]) if f else (0, total)
            entry = {
                **ident,
                "id": r["id"],
                "source": r["url"],
                "total_uM": total,
                "first_reading_uM": min(doses),
                "first_pair_uM": first or "",
                "ever_at_total": int(first is not None and total >= first),
                "binding": int(bool(f)),
                "fraction_low": f[0] if f else "",
                "fraction_high": f[1] if f else "",
                "low_uM": lo,
                "high_uM": hi,
                **describe(doses, lo, hi, ""),
                **describe(doses, 0, total, "total_"),
            }
            if entry["ever_at_total"] != entry["total_some_pair"]:
                raise ValueError("pair mismatch")
            summaries.append(entry)
            selected.append(entry)
        status.append(
            {
                **ident,
                "prior": t["reference"],
                "peak_min_uM": t["free_peak_min_uM"],
                "peak_max_uM": t["free_peak_max_uM"],
                "readings": len(doses),
                "first_reading_uM": min(doses),
                "first_pair_uM": first or "",
                "records": len(by[k]),
                "exact": len(by[k]) - flags["check identity"],
                "leads": len(eligible),
                "candidate_records": "|".join(r["id"] for r in eligible),
                "binding": int(bool(f)),
                "pair_at_some_total": int(any(e["ever_at_total"] for e in summaries)),
                "pair_possible": int(any(e["some_pair"] for e in summaries))
                if f
                else "",
                "pair_throughout_a_record": int(
                    any(e["always_pair"] for e in summaries)
                )
                if f
                else "",
                "both_checks_possible": int(
                    any(windows.CLEAR in e["direct"] for e in summaries)
                )
                if f
                else "",
                "particle_both_possible": int(
                    any(windows.CLEAR in e["particle"] for e in summaries)
                )
                if f
                else "",
                "both_before_binding": int(
                    any(windows.CLEAR in e["total_direct"] for e in summaries)
                ),
                "particle_before_binding": int(
                    any(windows.CLEAR in e["total_particle"] for e in summaries)
                ),
            }
        )
    save("candidates.csv", selected, check)
    save("inventory.csv", status, check)
    print(
        "Rows needing review",
        len(selected),
        "open comparisons",
        len(status),
        "matched",
        sum(bool(s["leads"]) for s in status),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
