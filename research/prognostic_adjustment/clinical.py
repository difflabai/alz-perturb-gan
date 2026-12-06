"""Check how the measured primary outcome relates to the treatment decision."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "functional_transport"))
from prepare import fetch

PLAN = json.loads((ROOT / "design.json").read_text())
STUDY = json.loads((ROOT.parent / "functional_transport/design.json").read_text())[
    PLAN["source"]
]


def clinical(path):
    import pyreadstat

    items = ["ADAS1_1", "ADAS1_2", "ADAS1_3", *["ADAS" + str(i) for i in range(2, 13)]]
    d, _ = pyreadstat.read_sav(
        path,
        usecols=[
            "Patientennummer",
            "Messzeitpunkt_Nummer",
            "Gruppe",
            "ADCS_ges",
            "ADAS_ges",
            *items,
        ],
    )
    present = d[items].notna().all(axis=1) & d.ADAS_ges.notna()
    scored = d.loc[present].copy()
    total = scored[items[:3]].mean(axis=1) + scored[items[3:]].sum(axis=1)
    np.testing.assert_allclose(total, scored.ADAS_ges, rtol=0, atol=1e-10)
    scored["eleven"] = total - scored.ADAS4
    before = scored[scored.Messzeitpunkt_Nummer.eq(1)].set_index("Patientennummer")
    after = scored[scored.Messzeitpunkt_Nummer.eq(2)].set_index("Patientennummer")
    out = []
    for code, g in before.groupby("Gruppe"):
        h = after.loc[g.index]
        diff = h.eleven - g.eleven
        memory = h.ADAS4 - g.ADAS4
        adl = h.ADCS_ges - g.ADCS_ges
        valid = diff.notna() & adl.notna()
        out.append(
            dict(
                arm=PLAN["active"] if code == 1 else PLAN["control"],
                paired=int(valid.sum()),
                reconstructed_11_item_change=diff.mean(),
                delayed_recall_errors_change=memory.mean(),
                total_score_change=(h.ADAS_ges - g.ADAS_ges).mean(),
                daily_function_change=adl.mean(),
                daily_function_maintained=int((valid & adl.ge(0)).sum()),
                cognition_worse_with_function_maintained=int(
                    (valid & adl.ge(0) & diff.gt(1e-8)).sum()
                ),
            )
        )
    return out


def main():
    rows = clinical(fetch(STUDY))
    pd.DataFrame(rows).to_csv(ROOT / "clinical.csv", index=False, float_format="%.9f")
    scenario = json.loads((ROOT / "reference_design.json").read_text())
    from sizing import normal_count, t_count

    rows = []
    for target in sorted({PLAN["planning_effect"], scenario["effect"]}):
        variance = 2 * scenario["sd"] ** 2
        n = normal_count(variance, target)
        rows.append(
            dict(
                reference=scenario["study"],
                sd=scenario["sd"],
                effect=target,
                analyzable_per_arm=int(np.ceil(n)),
                t_per_arm=t_count(variance, target),
            )
        )
    pd.DataFrame(rows).to_csv(ROOT / "reference_planning.csv", index=False)


if __name__ == "__main__":
    main()
