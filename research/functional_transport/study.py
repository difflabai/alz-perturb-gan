import pandas as pd
import pyreadstat


def read_source(path):
    d = pd.read_excel(path, usecols=["SubjectID", "ADCSADL", "ADCSADL_A"]).set_index(
        "SubjectID"
    )
    return d.rename(columns={"ADCSADL": "earlier", "ADCSADL_A": "later"})


def read_target(path, outcomes):
    fields = ["Patientennummer", "Gruppe", "Messzeitpunkt_Nummer", "ADCS_ges"]
    d, _ = pyreadstat.read_sav(str(path), usecols=fields)
    visit = d[d.Messzeitpunkt_Nummer.eq(3 if outcomes else 1)].set_index(
        "Patientennummer"
    )
    if outcomes:
        return pd.DataFrame({"later": visit.ADCS_ges})
    return pd.DataFrame(
        {
            "arm": visit.Gruppe.map({1: "home exercise", 2: "usual care"}),
            "earlier": visit.ADCS_ges,
        }
    )
