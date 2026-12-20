"""Audit same-structure cell counts, warning measurements and concentrations after locking scores."""

import argparse
import sys

import numpy as np
import pandas as pd

from retest_roster import DOSE, HERE, LEVEL, OUT, D, P, digest, locked, read, save

sys.path.insert(0, str(HERE.parent / "image_counts"))
import extract_counts as counts

ENDPOINT = {
    "alz": ["worst_tau", "worst_viability"],
    "osteo": ["mts0", "mts14", "alp", "alp_high"],
    "copd": [
        "donor1",
        "donor2a",
        "repurchase_increased_growth",
        "increased_bronchosphere_area",
    ],
}


def samples(x):
    if not x.inchikey.is_unique or not x.key.is_unique or x.inchikey.isna().any():
        raise ValueError("Missing or repeated identity")
    lookup = (
        x[["key", "name", "inchikey"]]
        .set_index("inchikey", verify_integrity=True)
        .assign(role="test")
    )
    _, blocks = counts.layout()
    versions = dict(tuple(counts.records().groupby("broad_id")))
    candidates = []
    for sample, rows in blocks.groupby("sample_id"):
        if sample in counts.SPECIAL:
            continue
        rec = counts.material(rows, versions.get(sample), lookup)
        if "key" in rec:
            candidates.append(dict(sample_id=sample, layout=rows.layout.iloc[0], **rec))
    options = pd.DataFrame(candidates)
    valid = options.decision.eq("include")
    options["use"] = valid & ~options.key.where(valid).duplicated(False)
    q = options[options.use]
    if (
        not q.key.is_unique
        or not q.sample_id.is_unique
        or not np.array_equal(q.inchikey, x.set_index("key").inchikey.loc[q.key])
    ):
        raise ValueError("Duplicate or conflicting structure")
    return options, q


def closest(t, measured):
    if measured.duplicated(["key", "level"]).any() or not t.key.is_unique:
        raise ValueError("Repeated measurement")
    v = t[["key", DOSE]].merge(measured, on="key", validate="1:m")
    v = v[v.n.ge(2)].copy()
    scaled = v[DOSE] / v.level
    v["distance"] = np.maximum(scaled, 1 / scaled)
    v = v[v.distance.le(2)].sort_values(["key", "distance", "level"])
    u = v.drop_duplicates("key", keep="first").drop(columns=[DOSE]).copy()
    u["within_one_percent"] = u.distance <= 1.01
    return u


def coverage(x, agg):
    a = closest(x, agg).rename(
        columns={"n": "count_plates", "level": "count_uM", "warning": "count_warning"}
    )
    t = x[
        [
            "key",
            "inchikey",
            "name",
            DOSE,
            "series",
            "n",
            "peak",
            "plausible",
            "first",
            "later",
            "weakest",
            "hit",
            "twice",
            "all_plates",
            "growth",
            "anchor",
            "panel",
            "A549",
            "follow",
        ]
    ].merge(a, on="key", how="left", validate="1:1")
    t["counts"] = t.count_warning.map({0: "no warning", 1: "warning"}).fillna("missing")
    if not t.count_warning.dropna().isin([0, 1]).all():
        raise ValueError("Missing count quality")
    t["strict_count"] = np.where(t.within_one_percent.eq(True), t.counts, "missing")
    v = read(
        HERE / "warnings/outcomes.csv", ["key", "um", "flag", *ENDPOINT[D]]
    ).rename(columns={"key": "inchikey", "um": "assay_uM", "flag": "lab_warning"})
    if D == "osteo":
        v["assay_uM"] = np.nan
    v["lab_available"] = True
    z = t.merge(v, on="inchikey", how="left", validate="1:1")
    z["lab_available"] = z.lab_available.eq(True)
    z["lab_same_level"] = np.where(
        z.lab_available & z.assay_uM.notna(),
        np.where(
            np.isclose(z.assay_uM, z[DOSE], rtol=0.01, atol=0), "within 1%", "different"
        ),
        "unknown",
    )
    return z


def run(check):
    t, _ = locked()
    x = read(P / "observed.csv.gz")
    pd.testing.assert_frame_equal(
        t[["key", "inchikey", DOSE]], x[["key", "inchikey", DOSE]], check_exact=True
    )
    if digest(counts.DATA / "archive.tar.gz") != counts.ARCHIVE:
        raise ValueError("Changed count source")
    options, ids = samples(x)
    wells, ctrl = counts.observed(ids)
    counts.save("controls.csv.gz", ctrl, True)
    if wells.duplicated(["key", "plate", "step"]).any():
        raise ValueError("Repeated well")
    agg = counts.summarize(wells)
    z = coverage(x, agg)
    prior = read(
        OUT / "levels.csv.gz",
        [*LEVEL, "name", "inchikey", "plates", "direct", "generated", "growth", "peak"],
    )
    kept = z[z.plausible & z.all_plates]
    cols = prior.loc[prior.key.isin(kept.key)].copy()
    if not set(kept.key) == set(cols.key):
        raise ValueError("Missing other concentrations")
    tables = [
        ("count_identity.csv", options),
        ("count_wells.csv.gz", wells),
        ("count_levels.csv.gz", agg),
        ("count_check.csv.gz", z),
        ("other_amounts.csv", cols),
    ]
    for name, data in tables:
        save(name, data, check)
    print(
        D,
        len(x),
        len(ids),
        z.counts.value_counts().to_dict(),
        z.strict_count.value_counts().to_dict(),
        z.lab_available.sum(),
        flush=True,
    )
    print(
        kept[
            [
                "name",
                DOSE,
                "growth",
                "counts",
                "count_uM",
                "count_plates",
                "ratio",
                "adjusted",
                "lab_available",
                "assay_uM",
                "lab_warning",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
