"""Adjudicate the published measurements independently of molecular predictions."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import synapse_panel as prep
    from synapse_panel import BAS, GREE, HERE, ROOT, B, I, identity
with local_imports():
    sys.path.insert(0, str(ROOT))
    from paper_watch.drug_screen.amyloid_check import crosscheck
require_local(prep)
if Path(crosscheck.__file__).parent != B:
    raise ValueError("Wrong source database")

DOSE = 12.5
PANEL = ["double", "triple"]
STRUCTURE = ["map2", "synapses", "b3t"]
SCALES = ["neurons", "astrocytes", "impedance"]
INPUTS = [
    HERE / "synapse_read.py",
    B / "bassil_readouts.csv",
    B / "crosscheck.py",
    I / "phenotypes.csv",
    I / "checks.json",
    I / "analyze.py",
    I / "synaptic_followup.csv",
]
SOURCE_PDF = "41467_2021_25344_MOESM1_ESM.pdf"


def replay(pdf, sheets):
    with local_imports():
        sys.path.insert(0, str(ROOT))
        from paper_watch.drug_screen.amyloid_check import extract_bassil
        from paper_watch.drug_screen.injury_screen import analyze
    a, b = extract_bassil.extract(pdf)
    for dest, t in [("bassil_library.csv", a), ("bassil_readouts.csv", b)]:
        if (B / dest).read_bytes() != t.to_csv(index=False).encode():
            raise ValueError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        where = Path(tmp)
        analyze.run(sheets, where)
        for name in [
            "checks.json",
            "phenotypes.csv",
            "shortlist.csv",
            "synaptic_followup.csv",
        ]:
            if (where / name).read_bytes() != (I / name).read_bytes():
                raise ValueError(name)
    print(
        len(a), len(b), "library and measurements verified, four control files verified"
    )


def label(values):
    return values.map({True: "pass", False: "fail"}).fillna("unknown")


def combined(left, right):
    # One definite failure precludes a joint hit. One hit alone does not settle it.
    return np.select(
        [(left == "fail") | (right == "fail"), (left == "pass") & (right == "pass")],
        ["fail", "pass"],
        default="unknown",
    )


def structural(t):
    if (
        not t.culture.isin(PANEL).all()
        or t.duplicated(["chemical", "culture", "dose_uM"]).any()
    ):
        raise ValueError("Not one row per exposure and culture")
    x = t.copy()
    complete = x[STRUCTURE].notna().all(axis=1) & (
        x.culture.eq("triple") | x.cux2.notna()
    )
    adverse = x.b3t.lt(0) | x.cux2.lt(0)
    p = (x.map2 >= 30) & (x.synapses >= 30) & ~adverse
    x["outcome"] = label(p.where(complete))
    x["single_marker"] = label(
        x[STRUCTURE + ["cux2"]].max(axis=1).ge(30).where(complete)
    )
    x["disagree"] = complete & x.outcome.ne(x.single_marker)
    x["negative_axon"] = x.b3t.lt(0)
    x["negative_neurons"] = x.cux2.lt(0)
    return x


def widedoses(data, panel):
    out = []
    fields = ["chemical", "key", "primary"]
    for dose in sorted(data.dose_uM.unique()):
        t = panel[fields].copy()
        for culture in PANEL:
            d = data[(data.dose_uM == dose) & (data.culture == culture)]
            t = t.merge(
                d[["chemical", "outcome"]].rename(columns={"outcome": culture}),
                on="chemical",
                how="left",
                validate="1:1",
            )
            t[culture] = t[culture].fillna("unknown")
        t["dose_um"] = dose
        t["outcome"] = combined(t.double, t.triple)
        t["reported"] = t[PANEL].ne("unknown").any(axis=1)
        t["both_reported"] = t[PANEL].ne("unknown").all(axis=1)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def lowest(wide):
    out = []
    for name, q in wide.groupby("chemical"):
        q = q.sort_values("dose_um")
        for label_, col in [
            ("both", "outcome"),
            ("double", "double"),
            ("triple", "triple"),
        ]:
            available = q[~q[col].eq("unknown")]
            good = available[available[col] == "pass"]
            if not len(good):
                continue
            i = good.iloc[0]
            lower = available[available.dose_um < i.dose_um]
            out.append(
                {
                    "chemical": name,
                    "key": i.key,
                    "primary": i.primary,
                    "culture": label_,
                    "lowest_observed": i.dose_um,
                    "next_lower": lower.dose_um.iloc[-1] if len(lower) else np.nan,
                    "lower_outcome": lower[col].iloc[-1] if len(lower) else "unknown",
                }
            )
    return pd.DataFrame(out)


def bassil(links):
    panel = links[links.source == BAS].rename(columns={"condition": "chemical"})
    data = pd.read_csv(B / "bassil_readouts.csv", float_precision="round_trip")
    if (
        len(panel) != 70
        or len(data) != 175
        or set(data.chemical) - set(panel.chemical)
        or not data.loc[data.culture == "triple", "cux2"].isna().all()
    ):
        raise ValueError("Unrecognized study")
    rows = structural(data)
    annotations = panel[["chemical", "key", "primary", "excluded"]]
    rows = rows.merge(annotations, on="chemical", validate="m:1")
    wide = widedoses(rows, panel)
    at = wide[wide.dose_um.eq(DOSE)].set_index("chemical", verify_integrity=True)
    archived = crosscheck.structural_conditions(data).reindex(at.index)
    for col in PANEL:
        if not at[col].equals(label(archived[col])):
            raise ValueError("Different structural outcome")
    if len(at) != 70 or at.primary.sum() != 52:
        raise ValueError("Coverage changed")
    return rows, wide, lowest(wide), at.reset_index()


def controls(data, ref):
    all_scores = []
    records = []
    for assay in SCALES:
        row = ref["controls"][assay]
        if len(row["plates"]) != 7 or row["same_direction_plates"] != 7:
            raise ValueError("Incomplete controls")
        x = data[assay + "_mean"].to_numpy()
        for plate in row["plates"]:
            h, d = plate["healthy_mean"], plate["disease_mean"]
            if (d - h) * (row["disease_mean"] - row["healthy_mean"]) <= 0:
                raise ValueError("Control direction mismatch")
            v = 1 - np.abs(x - h) / abs(d - h)
            all_scores.append(v)
            records.append(
                pd.DataFrame(
                    {
                        "condition": data.condition,
                        "assay": assay,
                        "plate": plate["plate"],
                        "movement": v,
                    }
                )
            )
    low = np.min(np.stack(all_scores), axis=0)
    np.testing.assert_allclose(
        low, data.least_favorable_plate_score, rtol=2e-5, atol=2e-5, equal_nan=True
    )
    return pd.concat(records, ignore_index=True)


def validation(t):
    n = t[[k + "_wells" for k in SCALES]].min(axis=1)
    x = t[[k + "_score" for k in SCALES]].min(axis=1, skipna=False)
    half = t[[k + suffix for k in SCALES for suffix in ["_half1", "_half2"]]].min(
        axis=1, skipna=False
    )
    np.testing.assert_allclose(x, t.weakest_mean, equal_nan=True)
    np.testing.assert_allclose(half, t.weakest_half, equal_nan=True)
    complete = (n >= 4) & x.notna() & half.notna()
    passes = x.ge(0.25) & half.gt(0)
    if not complete.equals(t.complete) or not passes.equals(t.phenotype_gate):
        raise ValueError("Different injury screen rule")
    return label(passes.where(complete))


def greenberg(links):
    t = pd.read_csv(I / "phenotypes.csv", float_precision="round_trip")
    t["outcome"] = validation(t)
    t["median_positive"] = label(t.weakest_median.gt(0).where(t.complete))
    t["every_plate_positive"] = label(
        t.least_favorable_plate_score.gt(0).where(t.complete)
    )
    t["every_plate_quarter"] = label(
        t.least_favorable_plate_score.ge(0.25).where(t.complete)
    )
    t["plate_robust"] = combined(t.outcome, t.every_plate_positive)
    t["condition"] = t.condition.map(identity.condition_key)
    panel = links[links.source.eq(GREE)]
    joined = panel[
        ["condition", "label", "key", "primary", "dose_um", "schedule", "excluded"]
    ].merge(t, on="condition", validate="1:1", suffixes=("_source", ""))
    if (
        len(joined) != 64
        or len(t) != 64
        or joined.primary.sum() != 52
        or joined.complete.sum() != 57
        or joined.outcome.eq("pass").sum() != 10
    ):
        raise ValueError("Different source roster")
    np.testing.assert_allclose(
        pd.to_numeric(joined.dose_um_source, errors="coerce"),
        joined.dose_um,
        equal_nan=True,
    )
    plates = controls(joined, json.loads((I / "checks.json").read_text()))
    if (
        not set(joined.loc[joined.primary, "key"])
        or joined.loc[joined.primary, "key"].duplicated().any()
    ):
        raise ValueError("Repeated drug")
    return joined.drop(columns="dose_um_source"), plates


def labels(links):
    b, d, low, at = bassil(links)
    g, ctrl = greenberg(links)
    main = {}
    for source, t, name, flags in [
        (BAS, at, "chemical", ["double", "triple", "reported", "both_reported"]),
        (
            GREE,
            g,
            "label",
            [
                "complete",
                "every_plate_positive",
                "weakest_half",
                "weakest_mean",
                "plate_robust",
                "median_positive",
            ],
        ),
    ]:
        q = (
            t.loc[t.primary, ["key", name, "dose_um", "outcome", *flags]]
            .rename(columns={name: "label"})
            .copy()
        )
        if source == GREE:
            q["reported"] = q.complete
        if not q.key.is_unique or len(q) != 52:
            raise ValueError("Drug count changed")
        main[source] = q.set_index("key", verify_integrity=True).sort_index()
    shared = (
        main[BAS]
        .join(main[GREE], how="inner", lsuffix="_bassil", rsuffix="_greenberg")
        .reset_index()
    )
    if len(shared) != 2:
        raise ValueError("Unexpected overlap")
    return main, [b, d, low, g, ctrl, shared]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--sheets", type=Path)
    args = p.parse_args()
    if args.pdf and args.sheets:
        replay(args.pdf, args.sheets)
    elif args.pdf or args.sheets:
        p.error("Supply both the supplement and workbooks")
    a, files = labels(prep.frozen()[0])
    for source, z in a.items():
        print(source, z.outcome.value_counts().to_dict())
