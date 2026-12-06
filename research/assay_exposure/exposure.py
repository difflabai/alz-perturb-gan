"""Trace the candidate to its original screen and published exposure measurements."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    prior = json.loads((ROOT.parent / "candidate_translation/panel.json").read_text())
    catalog = read_csv(REPO / prior["catalog"])
    m = json.loads((ROOT / "measurements.json").read_text())
    (row,) = [r for r in catalog if r["ingredient"] == "BEXAROTENE"]
    score = float(row["predicted_joint"])
    joint_scores = [float(r["predicted_joint"]) for r in catalog]
    result = dict(
        candidate=row["ingredient"],
        catalog_size=len(catalog),
        listed_rank=int(row["reviewed_rank"]),
        joint_score=score,
        joint_score_rank_first=1 + sum(x > score for x in joint_scores),
        joint_score_rank_last=sum(x >= score for x in joint_scores),
        joint_hit_neighbors=int(row["joint_hits_among_five_neighbors"]),
        predicted_ab42_fraction=float(row["predicted_ab42"]),
        predicted_ratio_fraction=float(row["predicted_ratio"]),
        predicted_survival_fraction=float(row["predicted_survival"]),
        nominal_screen_to_approx_peak_csf=m["screen_uM"]
        * 1000
        / m["quantifiable_peak_csf_nM"],
    )

    (ROOT / "case.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
