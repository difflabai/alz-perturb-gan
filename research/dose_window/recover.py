"""Recover paired cortical neurite and neuron-count dose series from the EPA snapshot."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from prepare import DOSES, ROOT, write

sys.path.insert(0, str(ROOT.parent / "molecular_counterscreen"))
from extract import identity

SOURCE = ROOT.parents[1] / "paper_watch/drug_screen/neuronal_tolerance"


def extract(out, endpoints=(3069, 3070)):
    hashes = json.loads((ROOT / "source_hashes.json").read_text())
    for name, digest in hashes.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed source {name}")
    ids = pd.read_csv(SOURCE / "identity_audit.csv").merge(
        pd.read_csv(SOURCE / "identity_snapshot.csv")[["dtxsid", "preferredName"]],
        validate="one_to_one",
    )
    ids = ids.dropna(subset=["parent"]).copy()
    ids[["point", "scaffold"]] = pd.DataFrame(
        [identity(s) for s in ids.parent], index=ids.index
    )
    ids = ids.dropna(subset=["point"])
    raw = pd.read_csv(SOURCE / "curve_snapshot.csv.gz", dtype={"sample": str})
    records = []
    for row in raw[raw.aeid.isin(endpoints)].itertuples():
        doses = [float(v) for v in row.concentrations_uM.split("|")]
        readings = [float(v) for v in row.normalized_responses_pct.split("|")]
        if len(doses) != len(readings):
            raise ValueError("unpaired raw concentrations")
        v = pd.Series(readings, index=doses).groupby(level=0).median().reindex(DOSES)
        prefix = "r" if row.aeid == endpoints[0] else "c"
        records.append(
            {
                "sample": row.sample,
                "dtxsid": row.dtxsid,
                "endpoint": prefix,
                **{i: y for i, y in enumerate(v)},
            }
        )
    raw = pd.DataFrame(records).set_index(["sample", "dtxsid", "endpoint"])
    if not raw.index.is_unique:
        raise ValueError("duplicate source sample")
    paired = (
        pd.concat(
            [raw.xs(e, level="endpoint").add_prefix(e) for e in ["r", "c"]], axis=1
        )
        .dropna()
        .reset_index()
        .merge(ids, on="dtxsid", validate="many_to_one")
    )
    cols = [f"{e}{i}" for e in ["r", "c"] for i in range(7)]
    # Give each substance equal weight after collapsing its paired complete source samples.
    curves = (
        paired.groupby(["point", "dtxsid"])[cols]
        .median()
        .groupby(level="point")
        .median()
    )
    panel = (
        ids[ids.dtxsid.isin(set(raw.index.get_level_values("dtxsid")))]
        .sort_values(["point", "preferredName"])
        .drop_duplicates("point")
        .set_index("point")
    )
    panel = (
        panel[["preferredName", "scaffold"]]
        .rename(columns={"preferredName": "name"})
        .join(curves)
    )
    panel["n_series"] = (
        paired.groupby("point").size().reindex(panel.index, fill_value=0)
    )
    write(panel.reset_index(), out / "curves.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extract(args.out)
