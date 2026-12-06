"""Select one comparison per trial and reserve entire trials before fitting."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DISEASE_TRIALS = {
    "chyu-2010",
    "goldberg-2019",
    "korpelainen-2006",
    "kronhed-2009",
    "lamb-2018",
    "miko-2018",
    "ohman-2016",
}


def write(name, frame):
    frame.to_csv(ROOT / name, index=False, float_format="%.15g")


def main():
    source = pd.read_csv(ROOT / "source.csv")
    if (len(source), source.trial.nunique()) != (36, 30):
        raise ValueError("incomplete source panel")
    selected = []
    source["role"] = "other follow-up"
    for trial, group in source.groupby("trial", sort=True):
        if trial in DISEASE_TRIALS:
            source.loc[group.index, "role"] = "disease-specific population"
        elif trial == "tuvemo-johnson-2021":
            source.loc[group.index, "role"] = (
                "two arms share a control at the same visit"
            )
        elif group[["active_rate", "control_rate"]].isna().any().any():
            source.loc[group.index, "role"] = "arm rates unavailable"
        else:
            index = min(
                group.index,
                key=lambda i: (
                    abs(source.at[i, "months"] - 12),
                    source.at[i, "months"],
                ),
            )
            selected.append(index)

    ordered = sorted(
        selected, key=lambda i: hashlib.sha256(source.at[i, "trial"].encode()).digest()
    )
    for i, index in enumerate(ordered):
        source.loc[index, "role"] = (
            "calibration" if i < 6 else "community_test" if i < 10 else "development"
        )
    write("selection.csv", source[["trial", "pdf_page", "months", "active_n", "role"]])
    panel = source.loc[ordered].rename(columns={"trial": "point"})
    panel["compound"] = panel.point
    panel["proxy"] = np.log(panel.control_rate)
    panel["target"] = np.log(panel.active_rate)
    dev = panel[panel.role == "development"]
    inputs = ["compound", "point", "proxy"]
    write("development.csv", dev[inputs + ["target"]])
    reserved = panel[panel.role != "development"]
    ext = pd.read_csv(ROOT / "external_inputs.csv")
    if (
        set(panel.point) & set(ext.compound)
        or ext.point.duplicated().any()
        or (ext.control_rate <= 0).any()
    ):
        raise ValueError("invalid external inputs")
    ext["proxy"] = np.log(ext.control_rate)
    write(
        "reserved_inputs.csv",
        pd.concat([reserved[inputs], ext[inputs]], ignore_index=True),
    )
    write(
        "calibration.csv",
        reserved.loc[reserved.role == "calibration", ["point", "active_rate"]],
    )
    write(
        "community_test.csv",
        reserved.loc[reserved.role == "community_test", ["point", "active_rate"]],
    )


if __name__ == "__main__":
    main()
