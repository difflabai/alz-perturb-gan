"""Compare ADCS-ADL change with activity items and the patient's own QoL score."""

import sys

import pandas as pd
import pyreadstat
from common import PREVIOUS, TRIAL, crosstab, write

sys.path.insert(0, str(PREVIOUS))
from prepare import fetch, keyed


def collateral(trial, forecasts):
    items = ["ADCS2", "ADCS3", "ADCS4"]
    fields = items + ["Qol_AD_P_ges"]
    raw, _ = pyreadstat.read_sav(
        str(fetch(TRIAL["target"])),
        usecols=["Patientennummer", "Messzeitpunkt_Nummer", *fields],
    )

    def visit(n):
        return raw[raw.Messzeitpunkt_Nummer == n].set_index("Patientennummer")[fields]

    delta = visit(3) - visit(1)
    # A documented decline in any item suffices. Ruling it out needs all three.
    falls = delta[items].lt(0).any(axis=1)
    extra = pd.DataFrame(
        {
            "basic_activity_loss": falls.where(
                falls | delta[items].notna().all(axis=1)
            ),
            "patient_qol_loss": delta.Qol_AD_P_ges.lt(0).where(
                delta.Qol_AD_P_ges.notna()
            ),
        }
    )
    d = trial.merge(keyed(extra, "target"), on="key", validate="one_to_one")
    write(
        pd.DataFrame(
            crosstab(d, "basic_activity_loss") + crosstab(d, "patient_qol_loss")
        ),
        "collateral.csv",
    )
