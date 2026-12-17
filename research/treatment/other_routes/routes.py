"""Audit catalogue leads for routes not in the product snapshot. No automatic evidence."""

import argparse
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reported_peaks"))
from thresholds import fractions, group, index, number, study_inputs

sys.path.insert(0, str(ROOT / "what_changes"))
import replay as prior

STUDY = prior.STUDY
ARCHIVE_SHA = "647b80d9cdac4a0517ce649570517dc1aff40545bdc84617ec9f1a56405f9c7a"
MICRO = {"μM": 1, "nM": 0.001, "pmol/mL": 0.001}
MASS = {
    "ng/mL": 1,
    "μg/mL": 1000,
    "μg/L": 1,
    "mg/L": 1000,
    "pg/mL": 0.001,
    "ng/L": 0.001,
}
ALIAS = {
    "ORAL TRANSMUCOSAL": "BUCCAL",
    "RESPIRATORY": "INHALATION",
    "OCULAR": "OPHTHALMIC",
}
FIELDS = (
    "id",
    "population_size",
    "application_pt",
    "experiment_type",
    "dose_value",
    "dose_units",
    "application_comment",
    "health_status",
    "population_comment",
)
WHY = {
    "benzyl alcohol": "A constituent of a nandrolone preparation. No supported free fraction.",
    "ciclopirox": "No supported free fraction in the earlier evidence. Oral cancer formulation.",
    "floxuridine": "A combination study. Administration and analyte require review. No supported free fraction.",
    "fomepizole": "No supported free fraction. A low-binding claim without numbers is insufficient.",
    "niacinamide": "Record linked to a combination with lovastatin. No supported free fraction. See the separate NEAT observations.",
    "triclosan": "No supported free fraction in the earlier reference. Check conjugates and protein binding separately.",
}


def save(name, rows, check, fields=None):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / name
    if check:
        if f.getvalue().encode() != path.read_bytes():
            raise ValueError(f"Changed {name}")
    else:
        path.write_bytes(f.getvalue().encode())


def convert(value, unit, mass):
    if unit not in MICRO and unit not in MASS:
        return None
    v = float(value)
    if not 0 < v < float("inf") or not 0 < float(mass) < float("inf"):
        raise ValueError("Invalid concentration or mass")
    return v * MICRO[unit] if unit in MICRO else v * MASS[unit] / float(mass)


def leads():
    now = index(prior.read("parent_levels/current.csv"))
    out = [
        r
        for r in prior.read("parent_levels/leads.csv")
        if now[r["key"]]["result"] == prior.GAP
        and r["listed_route"] == "0"
        and r["exact"] == "1"
        and r["value"]
    ]
    index(out, "id")
    return out


def archive(path, records):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Archive changed")
    original = index(records, "id")
    out = []
    with zipfile.ZipFile(path) as z, z.open("frdb/frdb-pk.tsv") as raw:
        for row in csv.DictReader(
            io.TextIOWrapper(raw, encoding="utf-8", newline=""), delimiter="\t"
        ):
            r = {k.removeprefix("pk_"): v for k, v in row.items()}
            if r["id"] not in original:
                continue
            o = original[r["id"]]
            for a, b in (
                ("cmax_value", "value"),
                ("cmax_units", "units"),
                ("source_uri", "url"),
                ("analyte_tissue", "matrix"),
                ("routes", "route"),
                ("age_group", "age"),
                ("analyte_pt", "analyte"),
            ):
                if o[b] != r[a] or r["species"] != "Homo sapiens":
                    raise ValueError((a, b, r["id"]))
            out.append({k: r[k] for k in FIELDS})
    if set(index(out, "id")) != set(original):
        raise ValueError("Missing metadata")
    return sorted(out, key=lambda t: int(t["id"]))


def needed(d):
    vals = sorted(d)
    if not vals:
        raise ValueError("No levels")
    return vals[0], next((v for v in vals if v >= 2 * vals[0]), None)


def reason(r):
    if r["age"] != "ADULT":
        return "Check age"
    if r["matrix"] not in {"PLASMA", "SERUM"}:
        return "Other sample"
    if r["units"] not in MICRO and r["units"] not in MASS:
        return "Check units"
    return "Screened"


def ceiling(levels, value):
    return max((v for v in levels if v <= value), default=None)


def review(r, why, a, b, total, hi):
    if why != "Screened":
        return why
    if r["id"] in ("4480", "4481"):
        return "Use the study median. The catalogue value differs."
    if r["id"] == "4482":
        return "Median checked in original study."
    if r["id"] == "4483":
        return "Enteral tablet result reported as blood. Hold the matrix pending verification."
    if r["name"] == "doxapram":
        return "Oral peak verified in Table 4 and text."
    if r["name"] == "penciclovir":
        return "Different administered molecule. Oral famciclovir produces penciclovir. Do not treat as oral penciclovir."
    if r["name"] == "isosorbide mononitrate":
        return "End-of-infusion observation only. Not a summary of individual maxima."
    if r["name"] == "telmisartan":
        return "Binding above 99.5 percent makes the free estimate an upper bound."
    if r["name"] == "phentolamine":
        return "Adults and route verified. Abstract gives no numerical peak."

    if r["name"] == "tirbanibulin":
        return "The phase I abstract does not verify each group peak. Check independent reports separately."
    if not b:
        return "Only one eligible original level"
    if total < b:
        return "Total below two levels"
    if hi < b:
        return "Free estimate below two levels"
    if r["name"] in WHY:
        return WHY[r["name"]]
    raise ValueError((r["id"], r["name"], a, b))


def possible(d, top):
    chosen = [v for v in d if v <= top]
    out = []
    for high in sorted(chosen):
        low = ceiling(chosen, high / 2)
        if low is not None:
            out.append((d[high], d[low]))
    return out


def coverage(d, tot, lo, hi):
    a, b = needed(d)
    q = {"first_uM": a, "pair_uM": b}
    for label, limit in (("total", tot), ("lower", lo), ("upper", hi)):
        q[label + "_one"] = int(limit >= a) if limit is not None else None
        q[label + "_pair"] = int(bool(b and limit >= b)) if limit is not None else None
    q["fraction_needed"] = b / tot if tot and b else None
    return q


def scan(data, records, more):
    extra = index(more, "id")
    if set(extra) != set(index(records, "id")):
        raise ValueError("Source metadata mismatch")
    studies = study_inputs()
    products = group(prior.read("extended/products.csv"))
    forms = index(prior.read("active_forms/medicines.csv"))
    status = index(prior.read("parent_levels/current.csv"))
    inv = index(prior.read("parent_levels/inventory.csv"))
    rows = []
    for r in records:
        k = r["key"]
        m = status[k]
        base = studies["enrolled"][k][0]
        routes = sorted({v for t in products[k] for v in t["route"].split("|")})
        route = r["route"].upper()
        if (
            not route
            or not routes
            or ALIAS.get(route, route) in routes
            or forms[k]["review"]
            or r["name"] != m["name"]
            or r["analyte_key"] != base["inchikey"]
        ):
            raise ValueError(k)
        lo, hi, _reference = fractions(k, m["reference"], studies)
        label = reason(r)
        total = (
            convert(r["value"], r["units"], r["mass"]) if label == "Screened" else None
        )
        low, high = (total * lo, total * hi) if total else (None, None)
        a, b = needed(data["profile", k])
        assert (a, b) == (
            number(inv[k]["first_reading_uM"]),
            number(inv[k]["first_pair_uM"]),
        )
        explanation = review(r, label, a, b, total, high)
        info = extra[r["id"]]
        out = {
            "key": k,
            "name": r["name"],
            "id": r["id"],
            "original_routes": "|".join(routes),
            "route": r["route"],
            "matrix": r["matrix"],
            "age": r["age"],
            "compound": r["compound"],
            "analyte": r["analyte"],
            "analyte_key": r["analyte_key"],
            "mass": r["mass"],
            "given": info["application_pt"],
            "participants": info["population_size"],
            "peak": r["value"],
            "units": r["units"],
            "status": label,
            "total_uM": total,
            "previous_free_min_uM": m["free_peak_min_uM"],
            "reference": m["reference"],
            "free_min": lo,
            "free_max": hi,
            "free_min_uM": low,
            "free_max_uM": high,
            "reason": explanation,
            "source": r["url"],
        }
        for view in prior.VIEWS:
            d = data[view, k]
            out.update(
                {
                    view + "_" + key: v
                    for key, v in coverage(d, total, low, high).items()
                }
            )
        rows.append(out)
    return rows


def run(path, check):
    records = leads()
    if path:
        save("records.csv", archive(path, records), check, FIELDS)
    more = prior.read("other_routes/records.csv")
    out = scan(prior.inputs()[1], records, more)
    save("screen.csv", out, check)
    print(STUDY, len(records), "records on", len({r["key"] for r in records}), "drugs")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--archive", type=Path)
    a.add_argument("--check", action="store_true")
    opt = a.parse_args()
    run(opt.archive, opt.check)
