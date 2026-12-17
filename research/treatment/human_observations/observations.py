"""Record concentrations of each assayed molecule. Do not transfer between prodrugs."""

import argparse
import json
import re
import sqlite3
from math import isfinite
from pathlib import Path

from archive import URL, outcomes, signature
from compare_bounds import confirmed
from expand import OBS, PEAKS
from tables import cross, projects, rows, save

MASS_NAMES = [
    "pindolol",
    "metoprolol",
    "riluzole",
    "imatinib",
    "lidocaine",
    "dabrafenib",
    "axitinib",
    "crizotinib",
    "ixazomib",
    "vortioxetine",
    "palbociclib",
    "olaparib",
    "alectinib",
    "talazoparib",
    "tepotinib",
    "quizartinib",
    "voriconazole",
    "vismodegib",
    "isoniazid",
    "linezolid",
    "nilotinib",
    "oxybutynin",
    "bosutinib",
    "cimetidine",
    "everolimus",
    "mycophenolic acid",
    "penicillin v",
    "probenecid",
    "selumetinib",
]
# The result reports a free peak, not necessarily direct assay of an entire free curve.
CALC = {
    "00692341",
    "01830816",
    "01912222",
    "02334800",
    "01894256",
    "02997176",
    "03546608",
}
PAPERS = {
    "00692341": "3171651",
    "01576406": "7539325",
    "01830816": "5084759",
    "01912222": "5089614",
    "02621047": "6282775",
    "02997163": "8249284",
    "02997176": "9314093",
    "02063230": "5412920",
    "05082909": "11271292",
    "00396084": "2588492",
    "00940017": "2786330",
}


def source(n):
    return (
        f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{PAPERS[n]}/" if n in PAPERS else ""
    )


SCALE = {
    "ng/mL": 1,
    "nanogram per milliliter": 1,
    "nanogram per milliliter (ng/mL)": 1,
    "mcg/L": 1,
    "μg/mL": 1000,
    "ug/ml": 1000,
    "mcg/mL": 1000,
    "mg/L": 1000,
    "ug/mL": 1000,
    "average concentration (ug/mL)": 1000,
}


def products(key, base):
    result = set()
    for p in projects(base).values():
        result.update(
            r["route"] for r in rows(p / "extended/products.csv") if r["key"] == key
        )
    return sorted(result)


def masses(base, dbfile, check):
    cohort = cross(base)
    if {r["key"]: r["name"] for r in rows("all_drugs.csv")} != {
        k: v[0] for k, v in cohort.items()
    }:
        raise ValueError("identity")
    db = sqlite3.connect(f"file:{dbfile}?mode=ro&immutable=1", uri=True)
    sql = """select c.standard_inchi_key,p.mw_freebase from molecule_dictionary m
    join compound_structures c using(molregno) join compound_properties p using(molregno)
    where m.chembl_id=?"""
    data = []
    for k, (name, inchikey, _) in sorted(cohort.items()):
        if name not in MASS_NAMES:
            continue
        (item,) = db.execute(sql, (k,))
        if item[0] != inchikey or not item[1] > 0:
            raise ValueError(name)
        data.append(
            {
                "key": k,
                "name": name,
                "inchikey": inchikey,
                "mass": item[1],
                "routes": "|".join(products(k, base)),
            }
        )
    db.close()
    if sorted(r["name"] for r in data) != sorted(MASS_NAMES):
        raise ValueError("mass")
    save("mass.csv", data, check)


def subset(directory):
    # Use one copy matching the hash checked across every query.
    identified = {}
    for r in rows("extended_links.csv.gz"):
        trial = r["trial"]
        n = trial[3:]
        if n in OBS and n not in identified:
            z = json.loads((directory / (r["key"] + ".json")).read_text())[trial]
            if (
                signature(z) != r["sha256"]
                or z["protocolSection"]["eligibilityModule"]["minimumAge"] != "18 Years"
            ):
                raise ValueError(n)
            identified[n] = z
    if set(identified) != OBS:
        raise ValueError("missing studies")
    return identified


def entries(o, index=0):
    counts = o["denoms"][0]
    if counts["units"] != "Participants":
        raise ValueError("denominator")
    cls = o["classes"][index]
    (cat,) = cls["categories"]
    for j, (g, c, m) in enumerate(
        zip(o["groups"], counts["counts"], cat["measurements"], strict=True)
    ):
        if g["id"] != c["groupId"] or g["id"] != m["groupId"] or int(c["value"]) <= 0:
            raise ValueError("arm")
        yield j, g, c["value"], m, cls.get("title", "")


def convert(mass, name, raw, unit, mult=None):
    if raw == "NA" or unit == "ng/mL/mg" and mult is None:
        return None
    if not (isfinite(float(raw)) and float(raw) > 0):
        raise ValueError("nonpositive")
    if unit == "uM":
        return float(raw)
    if unit == "ng/mL/mg":
        return float(raw) * mult / float(mass[name]["mass"])
    if mult is not None:
        raise ValueError("unexpected scale")
    return float(raw) * SCALE[unit] / float(mass[name]["mass"])


def series(base):
    mass = {r["name"]: r for r in rows("mass.csv")}
    series = []
    recs = subset(base)

    def add(
        name,
        n,
        i,
        o,
        row,
        kind,
        use,
        occasion="",
        num=None,
        multiplier=None,
        source_override=None,
    ):
        _j, g, people, m, cls = row
        unit = o["unitOfMeasure"]
        v = m["value"]
        title = g["title"]
        route = "INTRAVENOUS" if n == "00940017" else "ORAL"
        if route not in mass[name]["routes"].split("|"):
            raise ValueError("product")
        ng = convert(mass, name, v, unit, multiplier)
        if num is None:
            num = people
        series.append(
            {
                "key": mass[name]["key"],
                "name": name,
                "trial": "NCT" + n if n.isdigit() else n,
                "outcome": str(i),
                "group": g["id"],
                "group_label": title,
                "occasion": occasion or cls or o.get("timeFrame", ""),
                "denominator": people,
                "n_reading": num,
                "stat": o["paramType"],
                "value": v,
                "unit": unit,
                "spread": o.get("dispersionType", ""),
                "dispersion": m.get("spread", ""),
                "lower": m.get("lowerLimit", ""),
                "upper": m.get("upperLimit", ""),
                "multiplier_mg": multiplier,
                "level_uM": ng,
                "route": route,
                "kind": kind,
                "use": use,
                "url": source_override or URL + "NCT" + n + "?tab=results",
                "article": source(n),
            }
        )

    for n, (name, idx) in PEAKS.items():
        for i in idx:
            o = outcomes(recs[n])[i - 1]
            if (
                not (
                    "unbound" in o["title"].lower()
                    or "free" in o["title"].lower()
                    or "cmaxu" in o["title"].lower()
                )
                or len(o["classes"]) != 1
            ):
                raise ValueError("peak")
            if not re.search(
                r"oral|\bpo\b|mouth|capsule|tablet",
                json.dumps(o["groups"]),
                re.IGNORECASE,
            ):
                raise ValueError("route")
            for row in entries(o):
                kind = "calculated free peak" if n in CALC else "reported free peak"
                use = "study"
                if name == "alectinib":
                    kind = "calculated free peak"
                    use = "unit conflict"
                if name == "ixazomib":
                    use = "citrate product"
                if row[3]["value"] == "NA":
                    use = "missing"
                add(name, n, i, o, row, kind, use)
    n = "00396084"
    o = outcomes(recs[n])[16]
    for row in entries(o):
        name = "isoniazid" if row[0] == 0 else "linezolid"
        if name not in row[1]["title"].lower():
            raise ValueError("group")
        add(name, n, 17, o, row, "adjusted median peak", "study")
    n = "02063230"
    o = outcomes(recs[n])[5]
    for row in entries(o):
        mg = [50, None, 20, 50][row[0]]
        if mg is not None and not re.search(str(mg) + r"\s*mg", row[1]["description"]):
            raise ValueError("amount")
        add(
            "selumetinib",
            n,
            6,
            o,
            row,
            "normalized peak",
            "mixed amounts" if mg is None else "reconstructed",
            multiplier=mg,
        )
    n = "01014442"
    for i in [5, 6, 7, 8, 21, 22, 23, 24]:
        o = outcomes(recs[n])[i - 1]
        if "Free MPA" not in o["title"]:
            raise ValueError("identity")
        for row in entries(o):
            add(
                "mycophenolic acid",
                n,
                i,
                o,
                row,
                "reported free peak" if i <= 8 else "minimum",
                "mofetil product",
                o["title"].split(" at ")[-1],
            )
    n = "01292226"
    o = outcomes(recs[n])[5]
    for x, section in enumerate(o["classes"]):
        cls = section["title"]
        if "overall" in cls:
            continue
        people = re.search(r"\(n=(\d+)\)", cls)[1]
        if int(people) > int(o["denoms"][0]["counts"][0]["value"]):
            raise ValueError("repeated population")
        (row,) = entries(o, x)
        add(
            "mycophenolic acid",
            n,
            6,
            o,
            row,
            "fixed time",
            "mofetil product",
            num=people,
        )
    n = "05082909"
    for i in [1, 2]:
        o = outcomes(recs[n])[i - 1]
        for x in [1, 3]:
            for row in entries(o, x):
                if not row[4].startswith("Unbound penicillin"):
                    raise ValueError("fraction")
                add(
                    "penicillin v",
                    n,
                    i,
                    o,
                    row,
                    "fixed time",
                    "alone" if x == 1 else "combination",
                    o["timeFrame"] + " " + row[4],
                )
        j = i + 2
        o = outcomes(recs[n])[j - 1]
        row = list(entries(o))[1]
        if not row[1]["title"].startswith("Unbound Probenecid"):
            raise ValueError("drug")
        add("probenecid", n, j, o, row, "fixed time", "combination")
    n = "00940017"
    for i in [1, 7]:
        o = outcomes(recs[n])[i - 1]
        (row,) = entries(o, 1)
        if row[4] != "Voriconazole":
            raise ValueError("analyte")
        add(
            "voriconazole",
            n,
            i,
            o,
            row,
            "lung fluid total" if i == 7 else "plasma total",
            "context",
            o["timeFrame"],
            num="5" if i == 7 else None,
        )
    # Table 3 confirms the 4-hour result. No voriconazole value at 24 h.
    if float(series[-1]["value"]) != 48.3:
        raise ValueError("lung level")
    for hour, value, spread in [
        (4, "48.3", "7.6"),
        (8, "10.1", "10.8"),
        (12, "17.2", "13.3"),
    ]:
        if hour == 4:
            series[-1].update(
                spread="Standard Deviation",
                dispersion=spread,
                occasion="4 hours",
                stat="MEAN",
            )
        else:
            q = series[-1].copy()
            q.update(
                outcome="table 3",
                value=value,
                dispersion=spread,
                occasion=str(hour) + " hours",
                url=source(n),
                level_uM=convert(mass, "voriconazole", value, q["unit"]),
            )
            series.append(q)
    # Table 2 uses a different statistic. Preserve the original missing result.
    n = "02997176"
    (blank,) = [r for r in series if r["trial"] == "NCT" + n and r["use"] == "missing"]
    if (
        blank["group"] != "OG003"
        or blank["denominator"] != "2"
        or blank["outcome"] != "4"
    ):
        raise ValueError("study")
    series.append(
        dict(
            blank,
            outcome="table 2",
            stat="MEAN",
            value="4.518",
            lower="3.79",
            upper="5.24",
            spread="Full Range",
            dispersion="",
            level_uM=convert(mass, "talazoparib", "4.518", blank["unit"]),
            url=source(n) + "#bcp15294-tbl-0002",
            use="two people",
        )
    )
    for r in confirmed():
        n = r["study"].removeprefix("NCT")
        o = {
            "unitOfMeasure": "uM",
            "paramType": "MEAN",
            "dispersionType": "Standard Deviation",
        }
        z = (
            0,
            {"id": r["group_id"], "title": r["schedule"]},
            r["people"],
            {"value": r["free_uM"], "spread": r["sd_free"]},
            r["stage"],
        )
        add(
            "vismodegib",
            n,
            r["outcome"],
            o,
            z,
            "reported free peak" if r["measure"] == "peak" else "steady state",
            "study",
            source_override=r["source"],
        )
    if len(
        {(r["trial"], r["outcome"], r["group"], r["occasion"]) for r in series}
    ) != len(series):
        raise ValueError("duplicate")
    return sorted(
        series,
        key=lambda z: (z["name"], z["trial"], z["outcome"], z["group"], z["occasion"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("db", type=Path)
    p.add_argument("roots", nargs=3, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    masses(args.roots, args.db, not args.write)
    data = series(args.base)
    save("samples.csv", data, not args.write)
    print(
        "records",
        len(data),
        "drugs",
        len({r["key"] for r in data}),
        "study identifiers",
        len({r["trial"] for r in data}),
    )
