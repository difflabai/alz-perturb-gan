"""Reconstruct daily function and neuropsychiatric caregiver distress for each dyad."""

import json
import sys
from pathlib import Path

import pandas as pd
import pyreadstat
from clinical_result import component_counts, estimates, threshold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from data import trial_file


def run():
    items = [f"NPI_{letter}_B" for letter in "ABCDEFGHIJKL"]
    rows, _ = pyreadstat.read_sav(
        trial_file(),
        usecols=[
            "Patientennummer",
            "Gruppe",
            "Messzeitpunkt_Nummer",
            "ADCS_ges",
            *items,
        ],
    )
    if (
        not rows[items].stack().isin(range(6)).all()
        or not rows.ADCS_ges.dropna().between(0, 78).all()
    ):
        raise ValueError("Score outside the published scale")
    if rows.groupby("Patientennummer").Gruppe.nunique().ne(1).any() or set(
        rows.Gruppe
    ) != {1, 2}:
        raise ValueError("Inconsistent randomized arm")
    rows["distress"] = rows[items].sum(axis=1, min_count=len(items))
    visits = rows.pivot(
        index="Patientennummer",
        columns="Messzeitpunkt_Nummer",
        values=["ADCS_ges", "distress"],
    )
    groups = (
        rows.groupby("Patientennummer")
        .Gruppe.first()
        .map({1: "exercise", 2: "usual care"})
    )
    frame = pd.DataFrame(
        {
            "arm": groups,
            "benefit": threshold(visits["ADCS_ges"][3] - visits["ADCS_ges"][1], 0),
            "second": threshold(visits["distress"][1] - visits["distress"][3], 0),
        }
    )
    frame["response"] = frame.benefit & frame.second
    result = estimates(frame, ["exercise"], "usual care")
    result["components"] = component_counts(frame)
    result["distress_means"] = {
        arm: {
            str(int(v)): float(visits.loc[g.index, ("distress", v)].mean())
            for v in (1.0, 2.0, 3.0)
        }
        for arm, g in frame.groupby("arm")
    }
    (ROOT / "clinical.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
