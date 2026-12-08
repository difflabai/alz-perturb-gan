"""Load the released randomized memory-aid data, separately by stage and person."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import requests

HERE = Path(__file__).resolve().parent
URL = "https://files.osf.io/v1/resources/v459f/providers/osfstorage/616dde243842f9000ec7fd79"
SHA = "44c02c35d7b30aaa24b18c15a273b39bfcf003cf3ce1f7c3f37f3b7f3a73c6cc"
ARMS = {0: "recorder", 1: "reminder"}
WEEKS = [f"ExperimenterPMtasks_Week{i}" for i in range(1, 5)]
INPUTS = ["MTUSS_Total", "Pre_IADL"]


def source(cache):
    path = cache / "summary.sav"
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        r = requests.get(URL, timeout=45)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA:
            raise ValueError("Unexpected OSF download")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source data changed")
    return path


def design(cache):
    d, m = pyreadstat.read_sav(source(cache), usecols=["ID", "App_Condition", *INPUTS])
    assert m.variable_value_labels["App_Condition"] == {
        0: "Digital Recorder",
        1: "Reminder App",
    }
    assert len(d) == d.ID.nunique() == 52 and d[INPUTS].notna().all().all()
    d = d.drop(columns="ID").rename(columns={"App_Condition": "arm"})
    d["person"] = np.random.default_rng(17552).permutation(np.arange(1, 53))
    d["row"] = d.index
    d["held"] = False
    rng = np.random.default_rng(17551)
    for arm in ARMS:
        idx = d.index[d.arm.eq(arm)]
        assert len(idx) == 26
        d.loc[rng.choice(idx, 12, replace=False), "held"] = True
    return d.set_index("person").sort_index()


def read_columns(cache, people, cols):
    frames = []
    path = source(cache)
    for person, row in people.iterrows():
        values, _ = pyreadstat.read_sav(
            path,
            usecols=["App_Condition", *cols],
            row_offset=int(row["row"]),
            row_limit=1,
        )
        assert values.App_Condition.tolist() == [row.arm]
        values.index = [person]
        frames.append(values.drop(columns="App_Condition"))
    return people.join(pd.concat(frames), validate="one_to_one")


def later(frame):
    values = frame[WEEKS[1:]]
    assert ((values >= 0) & (values <= 1) | values.isna()).all().all()
    return values.mean(axis=1).where(values.count(axis=1) >= 2)


def training(cache):
    d = read_columns(cache, design(cache).query("not held"), WEEKS)
    d["later"] = later(d)
    result = {}
    for arm in ARMS:
        t = d[d.arm.eq(arm)].dropna(subset=[WEEKS[0], "later"])
        raw = t[[*INPUTS, WEEKS[0], "later"]].to_numpy(dtype="<f8")
        ids = t.index.to_numpy(dtype="<i8")
        assert len(t) >= 5 and (raw.std(axis=0) > 0).all()
        result[arm] = (
            raw,
            {
                "train_ids": ids,
                "input_sha256": np.array(
                    hashlib.sha256(
                        SHA.encode() + ids.tobytes() + raw.tobytes()
                    ).hexdigest()
                ),
            },
        )
    return result


def table(name, rows, write):
    s = pd.DataFrame(rows).to_csv(
        index=False, float_format="%.12g", lineterminator="\n"
    )
    file = HERE / name
    if write:
        file.write_text(s)
    elif s != file.read_text():
        raise AssertionError(name)
