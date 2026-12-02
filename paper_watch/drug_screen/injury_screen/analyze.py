"""Reconstruct the complete published day-30 cortical-culture screen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .identity import condition_key, load_identities

HERE = Path(__file__).resolve().parent
MAIN = "41467_2026_76837_MOESM4_ESM.xlsx"
SUP = "41467_2026_76837_MOESM5_ESM.xlsx"
HASHES = {
    MAIN: "7ddf704e8a6a905418b3ac846b604a936f6ad45c2e882ab386acfa394aed45ac",
    SUP: "6421a7a9fbc2b8701bf4a4582040d9489a000142b0143c51c696f69c5a545a22",
}
# (workbook, sheet, header row, last data row, first column, last column).
# All are inclusive Excel coordinates. Empty rows inside controls divide plates.
BLOCKS = {
    "neurons": [(MAIN, "Fig 3", 3, 236, 51, 65), (SUP, "Sup Figure 8", 3, 16, 32, 82)],
    "astrocytes": [
        (MAIN, "Fig 3", 3, 236, 79, 98),
        (SUP, "Sup Figure 8", 19, 36, 32, 72),
    ],
    "impedance": [
        (MAIN, "Fig 3", 3, 236, 2, 28),
        (SUP, "Sup Figure 7", 23, 133, 17, 54),
    ],
}
PLATES = {
    "neurons": ("Sup Figure 8", 3, 36, 16),
    "astrocytes": ("Sup Figure 8", 39, 250, 1),
    "impedance": ("Sup Figure 7", 3, 133, 1),
}
SPELLING = {
    "Amitriptylline": "Amitriptyline",
    "Quecertin": "Quercetin",
    "MPSIIIA": "MPS IIIA",
}
CONTROLS = ("Healthy", "MPS IIIA")


def clean_label(label):
    name = " ".join(label.replace("+", "").split())
    return SPELLING.get(name, name)


def read_sources(directory):
    sheets = {}
    for source, sha in HASHES.items():
        path = directory / source
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected source workbook: {source}")
        wb = load_workbook(path, read_only=True, data_only=True)
        for name in (
            ["Fig 3", "Fig 8"] if source == MAIN else ["Sup Figure 7", "Sup Figure 8"]
        ):
            sheets[source, name] = list(wb[name].values)
        wb.close()
    return sheets


def measurements(table, header, last, col):
    return np.array(
        [
            row[col - 1]
            for row in table[header:last]
            if isinstance(row[col - 1], (int, float))
        ],
        dtype=float,
    )


def read_endpoints(sheets):
    assays = {}
    ambiguous = []
    for assay, blocks in BLOCKS.items():
        conditions = {}
        for source, name, row, last, col_start, col_end in blocks:
            table = sheets[source, name]
            for col in range(col_start, col_end + 1):
                key = clean_label(table[row - 1][col - 1])
                if key in conditions:
                    ambiguous.append((assay, key))
                    conditions[key] = np.array(
                        []
                    )  # No provenance to assign the repeated label.
                else:
                    conditions[key] = measurements(table, row, last, col)
        assays[assay] = conditions
    return assays, ambiguous


def distance_score(treated, healthy, disease, statistic=np.mean):
    h, d, t = map(statistic, (healthy, disease, treated))
    gap = abs(h - d)
    if not gap:
        raise ValueError("Controls have the same summary value")
    return 1 - abs(t - h) / gap


def score_all(assays):
    rows = []
    names = sorted(set.union(*(set(v) for v in assays.values())) - set(CONTROLS))
    for name in names:
        row = {"condition": name}
        for endpoint, by_name in assays.items():
            t = by_name.get(name, np.array([]))
            h, d = (by_name[k] for k in CONTROLS)
            row[endpoint + "_wells"] = len(t)
            if len(t) < 4:
                continue
            row.update(
                {
                    endpoint + "_mean": t.mean(),
                    endpoint + "_score": distance_score(t, h, d),
                    endpoint + "_median_score": distance_score(t, h, d, np.median),
                    endpoint + "_half1": distance_score(t[::2], h[::2], d[::2]),
                    endpoint + "_half2": distance_score(t[1::2], h[1::2], d[1::2]),
                }
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["complete"] = frame[[k + "_wells" for k in assays]].min(axis=1) >= 4
    for output, suffixes in [
        ("weakest_mean", ["_score"]),
        ("weakest_median", ["_median_score"]),
        ("weakest_half", ["_half1", "_half2"]),
    ]:
        frame[output] = frame[[k + suffix for k in assays for suffix in suffixes]].min(
            axis=1, skipna=False
        )
    frame["phenotype_gate"] = (frame.weakest_mean >= 0.25) & (frame.weakest_half > 0)
    return frame


def plate_check(sheets, assays):
    result = {}
    for name, (sheet, header, last, first) in PLATES.items():
        table = sheets[SUP, sheet]
        by_plate = []
        for j in range(7):
            left = first + 2 * j
            if (
                tuple(map(clean_label, table[header - 1][left - 1 : left + 1]))
                != CONTROLS
            ):
                raise ValueError(f"Unexpected plate control headings: {sheet} {left}")
            h, d = [measurements(table, header, last, c) for c in (left, left + 1)]
            by_plate.append(
                {
                    "plate": j + 1,
                    "healthy_wells": len(h),
                    "disease_wells": len(d),
                    "healthy_mean": h.mean(),
                    "disease_mean": d.mean(),
                }
            )
        hc, dc = (assays[name][k] for k in CONTROLS)
        result[name] = {
            "healthy_wells": len(hc),
            "disease_wells": len(dc),
            "healthy_mean": hc.mean(),
            "disease_mean": dc.mean(),
            "plates": by_plate,
            "same_direction_plates": sum(
                int(
                    np.sign(p["disease_mean"] - p["healthy_mean"])
                    == np.sign(dc.mean() - hc.mean())
                )
                for p in by_plate
            ),
        }
    return result


def evaluate_market(scores, controls):
    identities = load_identities()
    if {condition_key(x) for x in scores.condition} != set(identities):
        raise ValueError("Missing or extra identity rows for this compound panel")
    rows = []
    for row in scores.to_dict("records"):
        identity = identities[condition_key(row["condition"])]
        row.update(
            {
                name: identity[name]
                for name in ("dose_um", "market_ingredients", "status")
            }
        )
        if row["complete"]:
            possible = [
                1
                - abs(row[k + "_mean"] - p["healthy_mean"])
                / abs(p["disease_mean"] - p["healthy_mean"])
                for k, control in controls.items()
                for p in control["plates"]
            ]
            row["least_favorable_plate_score"] = min(possible)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["market_pass"] = frame.phenotype_gate & frame.status.eq("matched")
    return frame


def synaptic_followup(sheets):
    table = sheets[MAIN, "Fig 8"]
    out = []
    for readout, columns in [
        ("excitatory_inhibitory_synapse_ratio", range(1, 7)),
        ("total_synapse_density", range(8, 14)),
    ]:
        groups = {
            clean_label(table[2][c - 1]): measurements(table, 3, len(table), c)
            for c in columns
        }
        h, d = (groups[k] for k in CONTROLS)
        for k, a in groups.items():
            out.append(
                {
                    "readout": readout,
                    "condition": k,
                    "n_wells": len(a),
                    "mean_relative_to_healthy": a.mean(),
                    "gap_score": distance_score(a, h, d),
                }
            )
    return pd.DataFrame(out)


def run(directory, out):
    sheets = read_sources(directory)
    assays, ambiguous = read_endpoints(sheets)
    controls = plate_check(sheets, assays)
    scores = evaluate_market(score_all(assays), controls)
    shortlist = scores[scores.market_pass].sort_values(
        ["weakest_mean", "condition"], ascending=[False, True]
    )
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "phenotypes.csv", index=False, float_format="%.7g")
    columns = [
        "condition",
        "dose_um",
        "market_ingredients",
        "neurons_score",
        "astrocytes_score",
        "impedance_score",
        "weakest_mean",
        "weakest_half",
        "weakest_median",
        "least_favorable_plate_score",
    ]
    shortlist[columns].to_csv(out / "shortlist.csv", index=False, float_format="%.7g")
    synaptic_followup(sheets).to_csv(
        out / "synaptic_followup.csv", index=False, float_format="%.7g"
    )
    (out / "checks.json").write_text(
        json.dumps(
            {
                "controls": controls,
                "duplicate_labels": ambiguous,
                "conditions": len(scores),
                "complete": int(scores.complete.sum()),
                "market": int(scores.status.eq("matched").sum()),
                "complete_market": int(
                    (scores.complete & scores.status.eq("matched")).sum()
                ),
                "phenotype_gate": int(scores.phenotype_gate.sum()),
                "market_pass": len(shortlist),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    run(args.source_directory, args.output)
