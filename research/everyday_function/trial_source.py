"""Read the public trial file and preserve one record per participant."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pandas as pd

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4401690.1/pone.0121478.s003.sav"
FILENAME = "ad_s1.sav"
SHA256 = "a9e829071cf0445e6ca7ac702bfebda6299e56aa905e4c0b1695dc4b2ae4b8fa"
LOW = 13
HIGH = 52
ACTIVE = "home exercise"
CONTROL = "usual care"
PRIMARY_UNIT = "patient-rated QoL-AD points"
SECONDARY_UNIT = "proxy-rated QoL-AD points"

RANDOMIZED = {ACTIVE: 15, CONTROL: 15}


def participants():
    cache = Path(
        os.environ.get(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache/difflab-participant-outcomes",
        )
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / FILENAME
    if not path.exists():
        with urlopen(
            Request(URL, headers={"User-Agent": "study-reproduction"}), timeout=45
        ) as resp:
            raw = resp.read()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("Unexpected downloaded trial file")
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Trial file checksum mismatch")
    data = read_trial(path)
    if data.index.has_duplicates or data.index.hasnans or data.arm.isna().any():
        raise ValueError("Missing or duplicate participant or group")
    for field in data.columns.drop("arm"):
        data[field] = pd.to_numeric(data[field], errors="raise")
    for field in ["baseline", "outcome"]:
        if not data[field].dropna().between(LOW, HIGH).all():
            raise ValueError(f"{field} outside rating scale")
    data["key"] = [
        hashlib.sha256(f"everyday-function-v17/{i}".encode()).hexdigest()
        for i in data.index
    ]
    data = data.sort_values("key")
    data["fold"] = data.groupby("arm").cumcount() % 2
    return data


def read_trial(path):
    import pyreadstat

    cols = [
        "Patientennummer",
        "Gruppe",
        "Messzeitpunkt_Nummer",
        "Qol_AD_P_ges",
        "Qol_AD_PPA_ges",
    ]
    rows, _ = pyreadstat.read_sav(path, usecols=cols)
    visits = rows.pivot(
        index="Patientennummer",
        columns="Messzeitpunkt_Nummer",
        values=["Qol_AD_P_ges", "Qol_AD_PPA_ges"],
    )
    baseline = rows.loc[rows.Messzeitpunkt_Nummer == 1].set_index("Patientennummer")
    arms = baseline.Gruppe.map({1: ACTIVE, 2: CONTROL})
    return pd.DataFrame(
        {
            "arm": arms,
            "baseline": visits["Qol_AD_P_ges"][1],
            "outcome": visits["Qol_AD_P_ges"][3],
            "secondary": visits["Qol_AD_PPA_ges"][3],
            "rater_pair": visits["Qol_AD_P_ges"][3] - visits["Qol_AD_PPA_ges"][3],
        }
    )
