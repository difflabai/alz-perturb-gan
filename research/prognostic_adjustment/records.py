import pandas as pd
import pyreadstat


def read_trial(path):
    fields = [
        "Patientennummer",
        "Messzeitpunkt_Nummer",
        "Gruppe",
        "ADAS_ges",
        "MMST_ges",
    ]
    d, _ = pyreadstat.read_sav(path, usecols=fields)
    before = d.loc[d.Messzeitpunkt_Nummer.eq(1)].set_index("Patientennummer")
    after = d.loc[d.Messzeitpunkt_Nummer.eq(2)].set_index("Patientennummer")
    return pd.DataFrame(
        dict(
            arm=before.Gruppe.map({1: "Home exercise", 2: "Usual care"}),
            baseline=before.ADAS_ges,
            companion=before.MMST_ges,
            outcome=after.ADAS_ges,
        )
    )
