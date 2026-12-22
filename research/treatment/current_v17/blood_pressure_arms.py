"""Rebuild the registry screen from posted arm labels before reading any numerical outcomes."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_panel as p
require_local(p)
P, HERE, D = p.P, p.HERE, p.D
PAGES = HERE.parent / "trial_events/pages.csv"
DATE = "2026-12-17T10:00:07"
PLAN = HERE / "BLOOD_PRESSURE_CHECKS.md"
LOCK = P / "arms.json"
TABLES = ("registry", "review", "arms")
REASONS = {
    "NCT00090259": "Two doses of losartan",
    "NCT00149227": "The comparison group could use different non-ARB treatments",
    "NCT00153062": "Telmisartan against placebo within each of two antiplatelet assignments",
    "NCT00170950": "Amlodipine against hydrochlorothiazide with the same benazepril background",
    "NCT00252694": "Candesartan against placebo in diabetes. The arm description specifies cilexetil",
    "NCT00252733": "Candesartan against placebo in diabetes. The protocol specifies cilexetil",
    "NCT00853658": "Aliskiren is outside the six comparison drugs",
    "NCT01035255": "Sacubitril plus valsartan compared with enalapril",
    "NCT01840072": "Blood pressure treatment strategy compared with usual care",
    "NCT01920711": "Sacubitril plus valsartan compared with valsartan alone",
    "NCT02185417": "Chlorthalidone against hydrochlorothiazide",
    "NCT02924727": "Sacubitril plus valsartan compared with ramipril",
    "NCT00555217": "Lisinopril added to losartan compared with losartan alone",
    "NCT00673790": "Nebivolol or hydrochlorothiazide or placebo on background treatment",
    "NCT00734630": "Added nebivolol compared with placebo",
    "NCT00814255": "Lisinopril and losartan used as part of background treatment",
    "NCT01234922": "Arms include both drugs but only six participants with cancer",
    "NCT01982695": "Direct comparison in cardiomyopathy in Duchenne muscular dystrophy. Only 23 enrolled",
    "NCT03461003": "Personalized prescribing strategy compared with usual care in children",
}
CONTRASTS = {
    "NCT00153062": [
        ["telmisartan", "placebo", "aspirin with extended release dipyridamole", 0, 1],
        ["telmisartan", "placebo", "clopidogrel", 2, 3],
    ],
    "NCT00170950": [["amlodipine", "hydrochlorothiazide", "benazepril", 0, 1]],
    "NCT00252694": [
        [
            "candesartan cilexetil",
            "placebo",
            "both groups include people with diabetes",
            0,
            1,
        ]
    ],
    "NCT00252733": [
        [
            "candesartan cilexetil",
            "placebo",
            "both groups include people with diabetes",
            0,
            1,
        ]
    ],
    "NCT02185417": [
        [
            "chlorthalidone",
            "hydrochlorothiazide",
            "prior use of hydrochlorothiazide",
            1,
            0,
        ]
    ],
}
PATTERNS = {
    drug: re.compile(r"\b" + re.escape(drug) + r"\b") for drug in p.IDS.values()
}


def names(module, groups):
    text = (str(module) + " " + str(groups)).lower()
    result = {drug for drug, pattern in PATTERNS.items() if pattern.search(text)}
    if "candesartan cilexetil" in result:
        result.discard("candesartan")
    return sorted(result)


def source(root):
    if json.loads((root / "version.json").read_text()) != {
        "apiVersion": "2.0.5",
        "dataTimestamp": DATE,
    }:
        raise ValueError("Different set of labels")
    seen = set()
    with PAGES.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            data = gzip.decompress((root / r["page"]).read_bytes())
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("Changed registry page")
            trials = json.loads(data)["studies"]
            if len(trials) != int(r["studies"]):
                raise ValueError("Study count")
            for t in trials:
                trial = t["protocolSection"]["identificationModule"]["nctId"]
                if trial in seen:
                    raise ValueError("Repeated study")
                seen.add(trial)
                yield t
    if len(seen) != 40836:
        raise ValueError("Incomplete study scan")


def describe(t):
    s = t["protocolSection"]
    a = s.get("armsInterventionsModule", {})
    ae = t.get("resultsSection", {}).get("adverseEventsModule", {})
    groups = ae.get("eventGroups", [])
    if len(groups) < 2:
        return None
    drugs = names(a, groups)
    if not drugs:
        return None
    key = s["identificationModule"]["nctId"]
    n = s["designModule"].get("enrollmentInfo", {}).get("count", 0)
    return {
        "trial": key,
        "updated": s["statusModule"]["lastUpdatePostDateStruct"]["date"],
        "size": n,
        "drugs": " | ".join(drugs),
        "groups": len(groups),
        "large": bool(n and n >= 3000),
        "primary": {p.PRIOR, "lisinopril"} <= set(drugs),
        "reviewed": False,
    }


def pairs(record, groups):
    key = record["trial"]
    if not record["large"] or key not in CONTRASTS:
        return
    group_ids = [f"EG{i:03}" for i in range(len(groups))]
    if group_ids != [x["id"] for x in groups]:
        raise ValueError("Unexpected group order")
    used = []
    for left, right, common, a, b in CONTRASTS[key]:
        if left not in record["drugs"].split(" | ") or (
            right != "placebo" and not {left, right} <= set(p.SURVEY)
        ):
            raise ValueError(f"Arm assignment for {key}")
        first, second = groups[a], groups[b]
        if left.endswith(" cilexetil") and left not in first["description"].lower():
            raise ValueError("Form not specific")
        if (
            left.split()[0] not in first["title"].lower()
            or ("hctz" if key == "NCT00170950" else right)
            not in second["title"].lower()
        ):
            raise ValueError("Arm label mismatch")
        used.extend([a, b])
        yield {
            "trial": key,
            "updated": record["updated"],
            "first": left,
            "second": right,
            "common": common,
            "first_id": first["id"],
            "second_id": second["id"],
            "first_arm": first["title"],
            "second_arm": second["title"],
        }
    if sorted(used) != list(range(len(groups))):
        raise ValueError("Missing or reused group")


def scan(root):
    register = []
    review = []
    arms = []
    for t in source(root):
        record = describe(t)
        if record is None:
            continue
        key = record["trial"]
        register.append(record)
        if not (record["large"] or record["primary"]):
            continue
        record["reviewed"] = True
        data = list(
            pairs(record, t["resultsSection"]["adverseEventsModule"]["eventGroups"])
        )
        arms.extend(data)
        review.append({**record, "kept": len(data), "reason": REASONS[key]})
    if (
        len(register) != 282
        or sum(q["large"] for q in register) != 12
        or len(review) != (12 if D == "osteo" else 19)
        or {v["trial"] for v in arms} != set(CONTRASTS)
        or len(arms) != 6
    ):
        raise ValueError("Arm screen mismatch")
    return {
        k: pd.DataFrame(t).sort_values("trial", kind="stable")
        for k, t in zip(TABLES, [register, review, arms], strict=True)
    }


def proof():
    source = [
        PLAN,
        PAGES,
        HERE / "blood_pressure_arms.py",
        p.RECEIPT,
        *(P / (k + ".csv") for k in TABLES),
    ]
    return {
        "project": D,
        "timestamp": DATE,
        "files": {str(k.relative_to(HERE.parent)): p.stamp(k) for k in source},
    }


def frozen():
    if json.loads(LOCK.read_text()) != proof():
        raise ValueError("Changed registry lock")
    return pd.read_csv(P / "arms.csv", keep_default_na=False)


def run(root, check):
    out = scan(root)
    for k, v in out.items():
        p.publish(P / (k + ".csv"), v, check)
    p.publish(LOCK, proof(), check)
    print(D, len(out["review"]), "reviewed", len(frozen()), "contrasts", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
