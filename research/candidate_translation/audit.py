"""Trace catalog identities to measured v17 inputs and reproduce arm contrasts."""

import csv
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ASSAY = HERE.parent / "functional_transfer"
FORMULATION = HERE.parent / "patient_outcomes" / "formulation.json"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_panel():
    spec = json.loads((HERE / "panel.json").read_text())
    source = REPO / spec["catalog"]
    if sha(source) != spec["catalog_sha256"]:
        raise ValueError("catalog changed; review the nominated records")
    catalog = rows(source)
    assays = {name: rows(ASSAY / name) for name in spec["assay_tables"]}
    recipe = json.loads(FORMULATION.read_text())
    if sha(FORMULATION) != spec["alz_formulation_sha256"]:
        raise ValueError("ALZ reference changed")
    for variant in recipe["variants"]:
        for seed in recipe["seeds"]:
            fit = json.loads((ASSAY / "fits" / f"{variant}-{seed}.json").read_text())
            if (fit["variant"], fit["seed"], fit["release"], fit["updates"]) != (
                variant,
                seed,
                recipe["release"],
                recipe["updates"],
            ):
                raise ValueError("checkpoint configuration mismatch")
            for name, expected in fit["sha256"].items():
                path = FORMULATION if name == FORMULATION.name else ASSAY / name
                if sha(path) != expected:
                    raise ValueError(f"checkpoint input changed: {name}")
    panel = []
    for entry in spec["panel"]:
        name = entry["name"]
        rank = None
        if entry["role"] == "screen candidate":
            selected = [r for r in catalog if r[spec["name_column"]] == name]
            if len(selected) != 1:
                raise ValueError(f"ambiguous catalog identity: {name}")
            rank = selected[0][spec["rank_column"]]
        matches = []
        for table, records in assays.items():
            for record in records:
                if record["compound"].casefold() == name.casefold():
                    fields = (
                        "compound",
                        "point",
                        "proxy",
                        "target",
                        "primary",
                        "ridge",
                    )
                    matches.append(
                        {
                            "table": table,
                            **{k: record[k] for k in fields if k in record},
                        }
                    )
        panel.append({**entry, "catalog_rank": rank, "assay_rows": matches})
    return panel


def wilson(events, total):
    # 95% Wilson score limits for one binomial proportion.
    z = 1.959963984540054
    p = events / total
    denominator = 1 + z**2 / total
    middle = (p + z**2 / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return middle - half, middle + half


def contrasts():
    results = []
    for row in rows(HERE / "clinical.csv"):
        active, control = (float(row[key]) for key in ("active", "control"))
        interval = None
        if row["active_n"] or row["control_n"]:
            na, nc = int(row["active_n"]), int(row["control_n"])
            if not (
                0 <= active <= na
                and 0 <= control <= nc
                and na * nc > 0
                and active.is_integer()
                and control.is_integer()
            ):
                raise ValueError("invalid event counts")
            la, ua = wilson(active, na)
            lc, uc = wilson(control, nc)
            a, c = active / na, control / nc
            # Newcombe hybrid score interval (method 10), independent arms.
            interval = [
                round(100 * (a - c - hypot(a - la, uc - c)), 3),
                round(100 * (a - c + hypot(ua - a, c - lc)), 3),
            ]
            active, control = 100 * a, 100 * c
        results.append(
            {
                "id": row["id"],
                "unit": row["difference_unit"],
                "active_minus_control": round(active - control, 3),
                "newcombe_95_percent": interval,
            }
        )
    return results


if __name__ == "__main__":
    output = {"panel": audit_panel(), "clinical_contrasts": contrasts()}
    (HERE / "audit.json").write_text(json.dumps(output, indent=2) + "\n")
