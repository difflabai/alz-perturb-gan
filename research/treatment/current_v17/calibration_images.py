"""Cross-check plate counts at nearby levels without changing any earlier grade."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_fit as f
    from calibration_core import HERE, ROOT, D, P, emit, read, stamp
require_local(f)
BASE = ROOT / "image_counts"
SOURCES = [
    BASE / "materials.csv",
    BASE / "development_wells.csv.gz",
    BASE / "listed_wells.csv.gz",
    BASE / "development.csv",
    BASE / "listed.csv",
]
FILES = [P / "image_levels.csv", P / "image_matches.csv"]


def records(t):
    drugs = t[["id", "key", "name", "um", "block"]].rename(
        columns={"key": "inchikey", "name": "assay_name"}
    )
    materials = read(SOURCES[0])
    materials = materials[
        materials.decision.eq("include") & materials.inchikey.isin(t.key)
    ]
    if not materials.inchikey.is_unique or not materials.key.is_unique:
        raise ValueError("Ambiguous identity")
    matched = drugs.merge(
        materials[["key", "name", "inchikey", "purity", "sample_id", "role"]],
        on="inchikey",
        how="left",
        validate="m:1",
    )
    raw = pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p in SOURCES[1:3]]
    )
    stored = pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p in SOURCES[3:]]
    )
    used = raw[raw.key.isin(materials.key)].copy()
    if used.duplicated(["plate", "well"]).any() or not used.sample_id.equals(
        used.key.map(materials.set_index("key").sample_id)
    ):
        raise ValueError("Material changed")
    np.testing.assert_allclose(
        used.ratio, used.cells / used.background, rtol=1e-12, atol=0, equal_nan=True
    )
    used["flag"] = used.ratio.lt(0.80)
    index = ["key", "step", "level"]
    agg = used.groupby(index, as_index=False).agg(
        n=("ratio", "count"),
        ratio=("ratio", "median"),
        below=("flag", "sum"),
        lowest=("ratio", "min"),
        highest=("ratio", "max"),
    )
    check = stored[stored.key.isin(materials.key)].set_index(
        index, verify_integrity=True
    )
    if len(agg) != len(check) or len(check) != 6 * len(materials):
        raise ValueError("Missing amount")
    tab = agg.set_index(index, verify_integrity=True)
    np.testing.assert_allclose(
        tab, check.loc[tab.index, tab.columns], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    levels = (
        matched.drop_duplicates("inchikey")
        .dropna(subset=["key"])[
            ["inchikey", "key", "name", "purity", "sample_id", "role"]
        ]
        .merge(agg, on="key", validate="1:m")
    )
    rows = matched.merge(agg, on="key", how="left", validate="m:m")
    rows["gap"] = np.abs(np.log2(rows.level / rows.um))
    rows["nearby"] = rows.gap.le(np.log2(1.25)) & rows.n.ge(2)
    closest = (
        rows.sort_values(["gap", "level"], na_position="last")
        .drop_duplicates(["id", "um"])
        .sort_values(["id", "um"])
    )
    if (
        len(closest) != len(t)
        or len(materials) != {"copd": 23, "osteo": 63, "alz": 23}[D]
    ):
        raise ValueError("Changed panel")
    return levels, closest


def run(check):
    t = f.frozen()[0]
    for file, table in zip(FILES, records(t), strict=True):
        emit(file, table, check)
    files = [*SOURCES, *FILES, HERE / "calibration_images.py", f.LOCK]
    emit(
        P / "image_checks.json",
        {str(s.relative_to(ROOT)): stamp(s) for s in files},
        check,
    )
    print(
        "nearby:",
        table.nearby.sum(),
        "of",
        len(t),
        "lower counts:",
        (table.nearby & table.ratio.lt(0.80)).sum(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
