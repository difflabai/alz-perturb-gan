"""Reproducible triage of intervention names and result titles, without rating trial effects."""

import argparse
import re
from collections import Counter
from pathlib import Path

import registry as reg

TERMS = {
    "donepezil": "donepezil|aricept",
    "galantamine": "galantamine|galanthamine|reminyl|razadyne",
    "candesartan": "candesartan|atacand",
    "lisinopril": "lisinopril|zestril|prinivil",
    "amlodipine": "amlodipine|norvasc",
    "lithium": "lithium|lithobid|eskalith",
    "metformin": "metformin|glucophage",
    "valacyclovir": "valacyclovir|valaciclovir|valtrex",
    "vitamin_e": r"alpha[ -]?tocopher(?:ol|yl)|vit(?:amin)?[. -]+e",
    "tiotropium": "tiotropium|spiriva",
    "roflumilast": "roflumilast|daliresp|daxas",
    "azithromycin": "azithromycin|zithromax",
    "acetylcysteine": "acetyl[ -]?cysteine|nac|fluimucil|mucomyst",
    "simvastatin": "simvastatin|zocor",
    "metoprolol": "metoprolol|lopressor|toprol",
    "bisoprolol": "bisoprolol|zebeta|cardicor",
    "varenicline": "varenicline|champix|chantix",
    "alendronate": "alendronate|alendronic acid|fosamax|binosto",
    "zoledronate": "zoledronate|zoledronic acid|reclast|aclasta|zometa",
    "chlorthalidone": "chlorthalidone|chlortalidone|hygroton",
    "hydrochlorothiazide": "hydrochlorothiazide|hctz|microzide",
    "vitamin_d": r"cholecalciferol|colecalciferol|vit(?:amin)?[. -]+d(?:[ -]*3)?",
    "testosterone": "testosterone|androgel|testogel",
}
ENDPOINTS = {
    "function": r"daily (?:life|living|activit|function)|everyday|functional activit|\b(?:adl|adls|iadl|basic adl|adcs[- ]?adl[a-z0-9]*|dad|faq|badls)\b|disability assessment",
    "dementia": r"\bdementia\b|diagnos(?:is|ed) of alzheimer|incident alzheimer|conversion to (?:ad|alzheimer)",
    "flare": r"exacerbat|\baecopd|flare[ -]?ups?",
    "fracture": r"fracture|\bbroken (?:bone|hip)",
}
AREAS = {
    "ad": ("function", "dementia"),
    "mci": ("function", "dementia"),
    "copd": ("flare",),
    "bone": ("fracture",),
}
PRODUCTS = {"DRUG", "DIETARY_SUPPLEMENT", "BIOLOGICAL"}


def interventions(study):
    return (
        study["protocolSection"]
        .get("armsInterventionsModule", {})
        .get("interventions", [])
    )


def outcomes(study):
    return (
        study["resultsSection"]
        .get("outcomeMeasuresModule", {})
        .get("outcomeMeasures", [])
    )


def aliases(it):
    return [it["name"], *it.get("otherNames", [])]


def panel(study):
    names = " | ".join(x for a in interventions(study) for x in aliases(a))
    return sorted(
        k
        for k, v in TERMS.items()
        if re.search(r"(?<![a-z])(?:" + v + r")(?![a-z])", names, re.IGNORECASE)
    )


def match_endpoint(title, queries):
    return sorted(
        k
        for k, v in ENDPOINTS.items()
        if any(k in AREAS[q] for q in queries) and re.search(v, title, re.IGNORECASE)
    )


def screen(study, source):
    p = study["protocolSection"]
    design = p["designModule"]
    eligible = any(v["type"] in PRODUCTS for v in interventions(study))
    queries = source["queries"].split("|")
    meds = panel(study)
    matches = [
        (o["type"], t)
        for o in outcomes(study)
        for t in match_endpoint(o["title"], queries)
    ]
    return {
        "nct_id": reg.identity(study),
        "queries": source["queries"],
        "enrollment": design.get("enrollmentInfo", {}).get("count", ""),
        "product": int(eligible),
        "names": "|".join(meds),
        "title_hits": "|".join(sorted({t for _, t in matches})),
        "primary": "|".join(sorted({t for role, t in matches if role == "PRIMARY"})),
    }


def summarize(rows):
    report = []
    for q in [*reg.QUERIES, "unique"]:
        subset = [r for r in rows if q == "unique" or q in r["queries"].split("|")]
        products = [r for r in subset if int(r["product"])]
        x = [r for r in products if r["title_hits"]]
        report.append(
            {
                "query": q,
                "studies": len(subset),
                "product": len(products),
                "any_panel": sum(bool(r["names"]) for r in products),
                "endpoint": len(x),
                "panel_endpoint": sum(bool(r["names"]) for r in x),
                "other_endpoint": sum(not r["names"] for r in x),
                "primary": sum(bool(r["primary"]) for r in x),
            }
        )
    return report


def main(cache, tables):
    rows = []
    for row in reg.read_csv(tables / "registry.csv"):
        study = reg.load(cache, row["nct_id"])
        for k, v in reg.summary(study).items():
            reg.check(row[k] == str(v), "Registry version mismatch")
        rows.append(screen(study, row))
    reg.save_csv(tables / "screen.csv", rows)
    reg.save_csv(tables / "denominator.csv", summarize(rows))
    print(Counter(v for r in rows for v in r["names"].split("|") if v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tables", type=Path, default=reg.HERE / "tables")
    args = parser.parse_args()
    main(args.cache, args.tables)
