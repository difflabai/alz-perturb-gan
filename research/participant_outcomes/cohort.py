"""Published Holthoff trial visits, collapsed to one row per randomized patient."""

import pandas as pd
import pyreadstat

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4401690.1/pone.0121478.s003.sav"
SHA256 = "a9e829071cf0445e6ca7ac702bfebda6299e56aa905e4c0b1695dc4b2ae4b8fa"
FILENAME = "ad_s1.sav"
FEATURES = ["baseline_adl", "baseline_mmse"]


ACTIVITIES = {"ADCS2": "walking", "ADCS3": "toileting", "ADCS4": "bathing"}


def read_participants(path):
    cols = ["Patientennummer", "Gruppe", "Messzeitpunkt_Nummer", "ADCS_ges", "MMST_ges"]
    df, _ = pyreadstat.read_sav(path, usecols=cols + list(ACTIVITIES))
    if df.groupby("Patientennummer").Gruppe.nunique().ne(1).any() or set(df.Gruppe) != {
        1,
        2,
    }:
        raise ValueError("inconsistent randomization codes")
    visits = df.pivot(
        index="Patientennummer", columns="Messzeitpunkt_Nummer", values="ADCS_ges"
    )
    baseline = df[df.Messzeitpunkt_Nummer.eq(1)].set_index("Patientennummer")
    patients = pd.DataFrame(
        dict(
            arm=baseline.Gruppe.eq(1).astype(int),
            baseline_adl=visits[1],
            baseline_mmse=baseline.MMST_ges,
            outcome=visits[2],
            later_adl=visits[3],
        )
    )
    # Item-level changes are descriptive follow-up outcomes and never enter the features.
    for source, activity in ACTIVITIES.items():
        item = df.pivot(
            index="Patientennummer", columns="Messzeitpunkt_Nummer", values=source
        )
        patients[activity] = item[2] - item[1]
    return patients


def training_outcome(frame):
    return frame.outcome.to_numpy()
