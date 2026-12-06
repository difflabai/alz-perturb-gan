"""Read the versioned participant workbook and construct the study outcomes."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

SOURCE = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0182123.s001"
SHA256 = "179dda913c150c589a62bd6da45c0a22b8e2f68179936fbd917ce5ba46423ae2"
FILENAME = "activity-patch.xlsx"
FEATURES = ["adl", "cognition", "wmh"]
GROUPED = True


def decode(path):
    d = pd.read_excel(path, engine="openpyxl")
    ids = d.SubjectID.astype(str)
    raw = d[["ADCSADL", "ADAScog", "ADCSADL_A", "ADAScog_A", "Group"]]
    if (
        raw.isna().any().any()
        or set(d.Group) != {1, 2}
        or len(d) != 198
        or ids.duplicated().any()
    ):
        raise ValueError("Unexpected patch cohort records")
    if not np.allclose(d.ADCSADL_A - d.ADCSADL, d.ADCSADL_B) or not np.allclose(
        d.ADAScog_A - d.ADAScog, d.ADAScog_B
    ):
        raise ValueError("Workbook change fields do not match endpoints")
    function = d.ADCSADL_A < d.ADCSADL
    cognition = d.ADAScog_A > d.ADAScog
    return pd.DataFrame(
        {
            "person": ids,
            "block": ids.str.extract(r"^(\d{2})", expand=False),
            "arm": 0,
            "adl": d.ADCSADL,
            "cognition": d.ADAScog,
            "wmh": d.Group - 1,
            "event": (function | cognition).astype(int),
            "adl_loss": function,
            "cog_loss": cognition,
            "adl_change": d.ADCSADL_B,
            "cog_change": d.ADAScog_B,
            "itch_or_rash": d[["Itch", "Rash"]].eq(1).any(axis=1),
        }
    )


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
        with urlopen(SOURCE, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Publisher file has changed")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Invalid cached workbook")
    data = decode(path)
    if data.person.duplicated().any() or data.person.isna().any():
        raise ValueError("Expected unique people")

    def key(value):
        return hashlib.sha256(
            ("activity-outcomes-v17/" + str(value)).encode()
        ).hexdigest()

    data["key"] = data.person.map(key)
    data = data.sort_values("key").reset_index(drop=True)
    if GROUPED:
        if data.block.isna().any():
            raise ValueError("Missing ID prefix")
        sizes = data.block.value_counts().to_dict()
        totals = [0, 0]
        fold = {}
        for block in sorted(sizes, key=lambda b: (-sizes[b], key(b))):
            half = int(totals[0] > totals[1])
            fold[block] = half
            totals[half] += sizes[block]
        data["fold"] = data.block.map(fold)
    else:
        data["fold"] = data.groupby("arm").cumcount() % 2
        data["block"] = data.key
    return data
