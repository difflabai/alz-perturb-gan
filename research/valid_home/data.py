"""Load VALID baseline assessments and only the requested families' follow-up rows."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://ndownloader.figshare.com/files/25038854"
SHA = "6d22bb545cb85d7f60aa43607adc7fa9e7f7dbfe868ea3786c8f0ff526f3dd2d"
FEATURES = ["badls", "mmse_total0", "iddd_total0", "scq_total0"]


def source(cache):
    cache.mkdir(exist_ok=True, parents=True)
    p = cache / "VALID_TRIAL_OUTCOMES_DATA.csv"
    if not p.exists():
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urlopen(URL, timeout=60) as r:
                tmp.write_bytes(r.read())
            assert hashlib.sha256(tmp.read_bytes()).hexdigest() == SHA
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == SHA
    return p


def key(purpose, i):
    return hashlib.sha256(f"valid-home-{purpose}-{i}".encode()).hexdigest()


def baseline(cache):
    cols = ["pair_id", "group", "therapist_id", "mean_badls0", *FEATURES[1:]]
    d = pd.read_csv(source(cache), usecols=cols).rename(columns={"pair_id": "id"})
    assert d.id.is_unique and d.group.value_counts().to_dict() == {
        "COTID": 249,
        "TAU": 219,
    }
    d["arm"] = d.group.eq("COTID").astype(int)
    d["badls"] = 20 * d.mean_badls0
    d["cluster"] = np.where(d.arm == 1, d.therapist_id, -d.id).astype(int)
    order = d.assign(hash=d.id.map(lambda i: key("hold", i))).sort_values("hash")
    held = (
        order.groupby("arm").cumcount() < order.groupby("arm").id.transform("size") // 2
    )
    d["held"] = held.reindex(d.index)
    return d


def outcomes(cache, d, cols):
    # File positions and pair IDs are verified separately to protect the split.
    keep = set(d.index)
    y = pd.read_csv(
        source(cache),
        usecols=["pair_id", *cols],
        skiprows=lambda i: i > 0 and i - 1 not in keep,
    ).set_index("pair_id")
    assert set(y.index) == set(d.id)
    return d.join(y, on="id", validate="one_to_one")


def design(cache):
    d = baseline(cache).dropna(subset=["badls"]).copy()
    med = d.loc[~d.held, FEATURES].median()
    assert med.notna().all()
    d[FEATURES] = d[FEATURES].fillna(med)
    return d


def training(cache):
    d = design(cache)
    g = outcomes(cache, d.loc[~d.held], ["mean_badls26"])
    return g.assign(gain=(20 * g.mean_badls26 - g.badls).le(0.001).astype(int))


def inputs(d, arm):
    g = d.loc[d.arm.eq(arm)].sort_values("id")
    raw = g[[*FEATURES, "gain"]].to_numpy(dtype=float)
    ids = g.id.to_numpy(dtype=np.int64)
    digest = hashlib.sha256(
        ids.astype("<i8").tobytes() + raw.astype("<f8").tobytes()
    ).hexdigest()
    return raw, {"train_ids": ids, "input_sha256": np.array(digest)}


def table(frame, name, write):
    path = HERE / name
    val = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if write:
        path.write_text(val)
    else:
        assert path.read_text() == val, name
