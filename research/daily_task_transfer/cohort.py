"""Read the verified Irish workbook while keeping assessment columns separate."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHA = "382044707a793259d98f142083f45ba186fc8f2474f36a10931fa0453ccea8a7"
URL = "https://ndownloader.figshare.com/files/48197626"
FEATURES = ["age", "baseline_adl"]


def source(cache):
    path = cache / "cs-adl.xlsx"
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urlopen(URL, timeout=45) as response:
                temporary.write_bytes(response.read())
            assert hashlib.sha256(temporary.read_bytes()).hexdigest() == SHA
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    return path


def irish(cache):
    names = {
        "Participant ID": "id",
        "Age": "age",
        "Diagnosis": "diagnosis",
        "Study group allocation": "arm",
        "MoCA score baseline": "screen",
        "ADCS-ADL Baseline Score": "baseline_adl",
    }
    d = pd.read_excel(source(cache), usecols=list(names)).rename(columns=names)
    assert (
        len(d) == 16
        and d.id.is_unique
        and d.baseline_adl.between(0, 78).all()
        and d.screen.between(0, 30).all()
    )
    assert set(d.arm) == {"Intervention group", "Control group"}
    d["program"] = d.arm.eq("Intervention group")
    return d


def allocate(scores, k):
    v = np.round(np.asarray(scores, dtype=float), 12)
    edge = np.partition(v, -k)[-k]
    above, ties = v > edge, v == edge
    return above + ties * ((k - above.sum()) / ties.sum())


def table(name, frame, write):
    path = HERE / name
    data = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if write:
        path.write_text(data)
    else:
        assert path.read_text() == data, name
