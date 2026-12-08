"""Validate the public response counts for the delayed People and Figures tasks."""

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyreadstat
import requests

HERE = Path(__file__).resolve().parent
URL = "https://data.mendeley.com/public-api/zip/s24bb5p42t/download/1"
FILE = "MTP_In_MCI_RCT.sav"
HASH = "96d55f52d3d72d6d9726404bfac20aca2db87cd0e89bb5e39222dfe1ad784f99"
PREFIXES = {"pre": "", "post": "post_", "three": "three_post_", "six": "six_post_"}
FIELDS = {
    "verbal": [
        "pR_rYes",
        "Wrong_Yes_verbal_recall",
        "pR_totalYes",
        "peopleRecall_right_responses",
    ],
    "visual": [
        "fR_rYes",
        "Wrong_Yes_visual_recall",
        "fR_totalYes",
        "figures_recall_right_responses",
    ],
}
FEATURES = ["pre_correct", "pre_wrong"]


def source(cache):
    file = cache / FILE
    if not file.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        with ZipFile(io.BytesIO(response.content)) as archive:
            [entry] = [x for x in archive.namelist() if Path(x).name == FILE]
            raw = archive.read(entry)
        if hashlib.sha256(raw).hexdigest() != HASH:
            raise ValueError("Unexpected SPSS payload")
        cache.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == HASH
    return file


def frame(cache, visits, reconstruct=False):
    columns = ["participant", "group_2"]
    for visit in visits:
        columns.extend(PREFIXES[visit] + x for task in FIELDS.values() for x in task)
    raw, _ = pyreadstat.read_sav(source(cache), usecols=columns)
    df = (
        raw[["participant", "group_2"]]
        .astype(int)
        .set_index("participant")
        .rename(columns={"group_2": "arm"})
    )
    assert df.index.is_unique and df.arm.value_counts().to_dict() == {0: 23, 1: 22}
    raw.index = df.index
    for _, group in df.groupby("arm"):
        ids = sorted(
            group.index, key=lambda i: hashlib.sha256(f"recall17/{i}".encode()).digest()
        )
        df.loc[ids, "fold"] = np.arange(len(ids)) % 3
    df["fold"] = df.fold.astype(int)
    for visit in visits:
        for modality, fields in FIELDS.items():
            vals = raw[[PREFIXES[visit] + f for f in fields]].copy()
            vals.columns = ["correct", "wrong", "submitted", "actual"]
            if reconstruct:
                vals["wrong"] = vals.submitted - vals.correct
            present = vals.notna().all(axis=1)
            valid = (
                present
                & vals.ge(0).all(axis=1)
                & vals.le(4).all(axis=1)
                & vals.eq(vals.round()).all(axis=1)
            )
            valid &= (
                (vals.correct + vals.wrong == vals.submitted)
                & (vals.correct <= vals.actual)
                & (vals.wrong <= 4 - vals.actual)
            )
            stem = f"{visit}_{modality}_"
            df[stem + "inconsistent"] = present & ~valid
            df[stem + "missing"] = ~present
            vals["net"] = vals.correct - vals.wrong
            df = df.join(vals.where(valid, axis=0).add_prefix(stem))
        for col in ("correct", "wrong", "submitted", "actual", "net"):
            df[f"{visit}_{col}"] = (
                df[f"{visit}_verbal_{col}"] + df[f"{visit}_visual_{col}"]
            )
    return df.sort_index()


def fit_data(df, fold, arm):
    train = df.loc[
        (df.fold != fold) & (df.arm == arm), FEATURES + ["three_net"]
    ].dropna()
    ids = train.index.to_numpy(dtype="<i8")
    raw = train.to_numpy(dtype="<f8")
    digest = hashlib.sha256(ids.tobytes() + raw.tobytes()).hexdigest()
    return raw, {"participant": ids, "input_sha256": np.array(digest)}


def table(name, data, write):
    content = data.to_csv(index=False, float_format="%.10f")
    path = HERE / f"{name}.csv"
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise AssertionError(f"{name} differs from the recorded output")
