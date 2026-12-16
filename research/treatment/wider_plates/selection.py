"""Save market-independent selections from the archived product models."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared_tests"))
import eligibility as e

ROUND = ROOT.parent / "rounds/2026-12-16-wider"


def ordered(check):
    _ranks, _groups, methods = e.inputs()
    rows = e.index(
        r for r in e.rows("repurpose/rankings.csv") if r["role"] == "history"
    )
    universe = e.index(e.rows("repurpose/universe.csv"))
    data = e.index(e.rows("extended/enrolled.csv"))
    if any(
        data[k]["group"] != "history"
        or data[k]["inchikey"] != universe[k]["inchikey"]
        or data[k]["old_role"] != "history"
        for k in rows
    ):
        raise ValueError("Changes to population")
    if {r["family"] for r in rows.values()} & {
        r["family"] for r in universe.values() if r["role"] == "fit"
    }:
        raise ValueError("training family")
    picks = e.pick(rows, methods, rows)
    e.public(ROUND / "picks.json", picks, check)
    e.public(
        ROUND / "round.json",
        {
            "title": f"{e.LABEL} · beyond two product directories",
            "endpoint": f"First and remaining plates both exceed the gene cutoff at 10 µM after 24 hours in {e.FREEZE['target_line']}. Missing or held repeats remain unknown.",
            "design": f"Retrospective. Ten picks per method among {len(rows)} previously ranked compounds with a catalog approval history but no product match in the two databases. This does not test current supply or clinical benefit.",
            "source": "research/treatment/wider_plates/PLAN.md",
        },
        check,
    )
    print(e.STUDY, len(rows), len(set().union(*picks.values())))
    return rows, picks


if __name__ == "__main__":
    ordered(e.checkarg())
