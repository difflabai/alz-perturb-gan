"""Select the highest usable repeat and a second at half or less, before using scores."""

import argparse
import json

import numpy as np
import pandas as pd

import repeat_roster as r
from repeat_measures import cd, frozen
from repeat_roster import DOSE, HERE, LEVEL, OUT, D, read

SOURCE = HERE / "more_levels"


def put(name, obj, check):
    r.save(SOURCE / name, obj, check)


def exact_rows(frame):
    if frame.duplicated(LEVEL).any():
        raise ValueError("Repeated amount")
    if (
        (frame.groupby("key")[["peak", "inchikey", "name"]].nunique(dropna=False) > 1)
        .any()
        .any()
    ):
        raise ValueError("Drug attributes change across levels")
    return frame[
        frame.set.eq("test") & frame.plates.ge(2) & frame[DOSE].le(frame.peak)
    ].copy()


def choose(frame):
    t = exact_rows(frame)

    def highest(group):
        return group.groupby("key")[DOSE].max()

    upper = highest(t)
    lower = highest(t[t[DOSE].le(t.key.map(upper) / 2)])
    t["high"] = t[DOSE].eq(t.key.map(upper)).astype(int)
    t["low"] = t[DOSE].eq(t.key.map(lower)).astype(int)
    z = t.loc[(t.high + t.low == 1) & t.key.isin(lower.index)].copy()
    if (
        not z.groupby("key")[["high", "low"]].sum().eq(1).all().all()
        or not z[DOSE].gt(0).all()
    ):
        raise ValueError("Malformed pairs")
    return z


def signature():
    return {
        str(f.relative_to(HERE)): cd.stamp(f)
        for f in (
            HERE / "MORE_LEVELS_PLAN.md",
            HERE / "more_select.py",
            OUT / "allocation.csv.gz",
            OUT / "pairs.csv",
            SOURCE / "recovered.csv",
        )
    }


def locked():
    frozen()
    if signature() != json.loads((SOURCE / "selection.json").read_text()):
        raise ValueError("Changed inputs")
    return read(SOURCE / "recovered.csv")


def run(check):
    frozen()
    a = read(OUT / "allocation.csv.gz")
    old = read(OUT / "pairs.csv")
    before = old.key[old.plates < 2]
    t = choose(a)
    y = old[["key", "inchikey", "smiles"]].drop_duplicates()
    if not set(t.key) <= set(y.key):
        raise ValueError("Unregistered new drug")
    z = t[LEVEL + ["name", "inchikey", "plates", "high", "low", "peak", "rule"]].merge(
        y, how="left", on=["key", "inchikey"], validate="m:1"
    )
    z["added"] = z.key.isin(before)
    z["side"] = np.where(z.high == 1, "high", "low")
    z["tag"] = z.key + "@" + z.side
    z["name"] = z.name.str.strip()
    v = old[~old.key.isin(before)].sort_values("tag", ignore_index=True)
    z = z.sort_values("tag", ignore_index=True)
    pd.testing.assert_frame_equal(
        v, z.loc[~z.added, v.columns].reset_index(drop=True), check_exact=True
    )
    existing = old[LEVEL + ["tag"]].dropna().rename(columns={"tag": "prior_tag"})
    z = z.merge(existing, on=LEVEL, how="left", validate="1:1")
    if not z.tag.is_unique or not z[DOSE].map(lambda x: float(f"{x:g}") == x).all():
        raise ValueError("Duplicate tag or rounded amount")
    put("recovered.csv", z, check)
    put("selection.json", signature(), check)
    locked()
    print(
        D,
        z.key.nunique(),
        int(z.added.sum()) // 2,
        int(z.smiles.isna().sum()),
        int((z.smiles.notna() & z.prior_tag.isna()).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
