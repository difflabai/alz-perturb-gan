import numpy as np
import pandas as pd
import pyreadstat


def read(path, action):
    cols = ["Patientennummer", "Messzeitpunkt_Nummer", "ADCS_ges", "MMST_ges", "Gruppe"]
    d, _ = pyreadstat.read_sav(path, usecols=cols)
    w = d.pivot(index="Patientennummer", columns="Messzeitpunkt_Nummer")
    first = w.ADCS_ges[1] - w.ADCS_ges[2]
    change = w.ADCS_ges[1] - w.ADCS_ges[3]
    y = (change >= 4).astype(float).where(change.notna())
    if action == "inputs":
        return pd.DataFrame(
            dict(
                first=first,
                companion=w.MMST_ges[1] - w.MMST_ges[2],
                flag=first.ge(4).astype(float).where(first.notna()),
                outcome=y,
            )
        )
    return pd.DataFrame(
        dict(
            outcome=y,
            value=change,
            arm=w.Gruppe[1].map({1: "Home exercise", 2: "Usual care"}),
        )
    )
