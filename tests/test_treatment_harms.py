"""Check the published risk contrasts and coverage of the frozen ALZ screen."""

import csv
import json
import re
from pathlib import Path

import pytest

from paper_watch.treatment_harms.compare import risk_difference

ROOT = Path(__file__).resolve().parents[1] / "paper_watch"
STUDY = ROOT / "treatment_harms"


def test_reported_intervals_reproduce_and_reverse_with_arm_order():
    trials = json.loads((STUDY / "event_counts.json").read_text())
    published = json.loads((STUDY / "risk_differences.json").read_text())
    for trial, data in trials.items():
        for event, counts in data["events"].items():
            n = data["denominators"]
            result = risk_difference(counts, n)
            assert result == published[trial][event]
            reversed_result = risk_difference(counts[::-1], n[::-1])
            assert result["difference_points"] == -reversed_result["difference_points"]
            assert result["interval_95_points"] == [
                -v for v in reversed(reversed_result["interval_95_points"])
            ]
    assert published["IDEAL"]["nausea"]["interval_95_points"] == [-21.61, -10.21]


def test_invalid_counts_and_zero_event_groups():
    with pytest.raises(ValueError):
        risk_difference([3, 1], [2, 2])
    with pytest.raises(ValueError):
        risk_difference([0, 0], [0, 2])
    result = risk_difference([0, 0], [3, 3])
    low, high = result["interval_95_points"]
    assert low < result["difference_points"] == 0 < high


def test_coverage_ledger_matches_all_frozen_selections():
    with (ROOT / "drug_screen/results/held_out_predictions.csv").open() as stream:
        drugs = list(csv.DictReader(stream))
    ledger_rows = re.findall(
        r"^\| [^|]+ \| (\d+-\d+-\d) \| (\d+) / (\d+) \|",
        (STUDY / "NETWORK_SHORTLIST.md").read_text(),
        re.MULTILINE,
    )
    reported = {cas: (int(fold), int(rank)) for cas, fold, rank in ledger_rows}
    selected = {}
    for fold in sorted({int(r["fold"]) for r in drugs}):
        ranked = sorted(
            (r for r in drugs if int(r["fold"]) == fold),
            key=lambda r: -float(r["network"]),
        )
        for rank, row in enumerate(ranked, 1):
            if row["network_selected"] == "True":
                selected[row["cas"]] = (fold, rank)
    hits = {r["cas"] for r in drugs if r["hit"] == "True"}
    assert len(ledger_rows) == len(selected) == 50
    assert reported == selected
    assert len(hits) == 13
    assert len(hits | selected.keys()) == 62
