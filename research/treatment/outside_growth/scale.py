"""Recover the release's ordered response transformations without response data."""

import argparse
import collections
import re

import pandas as pd

from archive_io import RAW, emit, read


def methods():
    method = dict(
        re.findall(r"\((\d+),'([^']+)'", (RAW / "mc3_methods.sql").read_text())
    )
    acts = collections.defaultdict(list)
    for m, k, p in re.findall(
        r"\((\d+),(\d+),(\d+),", (RAW / "mc3_aeid.sql").read_text()
    ):
        acts[int(k)].append((int(p), m))
    first = collections.defaultdict(list)
    for m, k, p in re.findall(
        r"\((\d+),(\d+),(\d+),", (RAW / "mc2_acid.sql").read_text()
    ):
        first[int(k)].append((int(p), m))
    info = dict(re.findall(r"\((\d+),'([^']+)'", (RAW / "mc2_methods.sql").read_text()))
    items = []
    for r in read("assays.csv").itertuples():
        pipeline = [method[m] for _, m in sorted(acts[r.aeid])]
        pre = [info[m] for _, m in sorted(first[r.acid])]
        if pre != ["none"]:
            raise ValueError((r.acid, pre))
        allowed = True
        if r.panel == "common":
            if pipeline != ["none"] or r.units != "percent_activity":
                raise ValueError("common method")
            label = "native"
            allowed = r.aeid != 1821
        elif (
            r.panel in ["airway", "immune"]
            and pipeline == ["none"]
            and r.units == "log10_fold_induction"
        ):
            label = "log10"
        elif (
            pipeline == ["bval.apid.nwlls.med", "resp.fc", "resp.log2"]
            and r.units == "log2_fold_induction"
        ):
            label = "log2"
        elif (
            pipeline[1:] == ["pval.zero", "resp.pc", "resp.multneg1"]
            and r.units == "percent_activity"
            and pipeline[0].startswith("bval.apid.")
        ):
            label = "relative"
        elif r.aeid == 2960 and pipeline == ["none", "resp.multneg1"]:
            label = "unresolved"
            allowed = False
        else:
            raise ValueError((r.aeid, pipeline))
        items.append(
            {
                "aeid": r.aeid,
                "process": "|".join(pipeline),
                "scale": label,
                "use": allowed,
            }
        )
    return pd.DataFrame(items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    t = methods()
    print(t.groupby(["scale", "use"]).size())
    emit("scale.csv", t, not a.write)
