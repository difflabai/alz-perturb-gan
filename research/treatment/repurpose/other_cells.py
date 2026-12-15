"""Join the listed panel to an earlier cell screen by full parent structure."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREATMENT = HERE.parent
EXPECTED = {"copd": (115, 2), "osteo": (79, 4), "alz": (225, 7)}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index(rows, column):
    result = {r[column]: r for r in rows}
    if len(result) != len(rows) or "" in result:
        raise ValueError(f"Ambiguous {column}")
    return result


def match(study):
    history = TREATMENT / "feedback/within"
    previous = index(read(history / "membership.csv"), "inchi")
    known = index(read(history / "development.csv"), "id")
    panel = index(
        [r for r in read(HERE / "assays.csv") if r["role"] == "listed"], "inchikey"
    )
    shared = sorted(set(previous) & set(panel))
    if (len(previous), len(shared)) != EXPECTED[study]:
        raise ValueError("Changed coverage")
    if study == "copd":
        airway = index(
            [r for r in read(TREATMENT / "airway/complete.csv") if float(r["um"]) == 5],
            "name",
        )
    elif study == "osteo":
        bone = index(read(TREATMENT / "morphology/observed.csv"), "key")
    else:
        counts = index(read(TREATMENT / "glia/confirmation.csv"), "code")
        plate = index(read(TREATMENT / "glia/stability.csv"), "code")
        amyloid = index(read(HERE / "views.csv.gz"), "key")
    for key in shared:
        old = previous[key]
        r = panel[key]
        recorded = known[old["id"]]
        if recorded["inchi"] != key or old["split"] != recorded["split"]:
            raise ValueError("Prior exposure to this measurement is unclear")
        result = {
            s: r[s]
            for s in [
                "key",
                "name",
                "inchikey",
                "target",
                "target_call",
                "pg_rank",
                "repeat_rank",
            ]
        }
        result.update(
            earlier_id=old["id"],
            earlier_split=old["split"],
            earlier_call=recorded["outcome"],
        )
        if study == "copd":
            source = airway[old["id"].removesuffix("@5uM")]
            result["airway_growth_z_5"] = source["z"]
            passed = float(source["z"]) > 1.96
        elif study == "osteo":
            source = bone[key]
            result.update(
                alp_dna_day14=source["seen_alp"],
                metabolism_day0=source["mts0"],
                metabolism_day14=source["mts14"],
            )
            healthy = min(float(source["mts0"]), float(source["mts14"])) >= 0.8
            if healthy and not source["seen_alp"]:
                raise ValueError("Indeterminate marker")
            passed = healthy and float(source["seen_alp"]) >= 1
        else:
            source = counts[old["id"]]
            other = amyloid[r["key"]]
            # The earlier plate used labetalol hydrochloride. Open Targets
            # 26.09 maps it to this parent, already matched by full InChIKey.
            parent = {"CHEMBL1200323": "CHEMBL429"}.get(old["id"], old["id"])
            if source["available"] != "3" or r["key"] != parent:
                raise ValueError("Different identity or incomplete counts")
            result.update(
                later_runs_passing=source["n_pass"],
                stable_after_each_plate=plate[old["id"]]["stable_after_each_plate"]
                if int(source["n_pass"]) >= 2
                else "",
                ab42=other["ab42"],
                ratio=other["ratio"],
                cell_count=other["survival"],
            )
            passed = int(source["n_pass"]) >= 2
        if ("pass" if passed else "fail") != recorded["outcome"]:
            raise ValueError("Different historical endpoint")
        yield result


def generate():
    study = json.loads((HERE / "freeze.json").read_text())["study"]
    rows = sorted(match(study), key=lambda r: r["name"])
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    destination = HERE / "other_cells.csv"
    data = generate()
    if args.check:
        if data != destination.read_text():
            raise SystemExit("Stale other_cells.csv")
    else:
        destination.write_text(data)
