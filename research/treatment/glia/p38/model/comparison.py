"""Check eight fixed RNA predictions against the previously released human-cell readout."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from p38_inference import (
    AXES,
    DRUGS,
    FOLDS,
    HERE,
    LOW,
    MODELS,
    SEEDS,
    disease,
    means,
    plan,
    recovery,
    replay,
    save,
    snapshot,
    unit,
    verify,
)

sys.path.insert(0, str(HERE.parent))
from distance import parts
from source import MAIN, normalize, sheets

HIGH_ROW = "losmapimod@20"
LOW_ROW = "losmapimod@" + LOW
OTHERS = [*AXES, "neflamapimod@20"]


def readout(x):
    c, a, l = parts(x)
    if min(y.shape[1] for y in [c, a, l]) < 2:
        raise ValueError("Too few main observations")
    drug = l.mean(1) - a.mean(1)
    control = x.X.to_numpy() - c.mean(1)
    return np.column_stack([drug, control, drug - control, c.mean(1) - a.mean(1)])


def references(profiles, frame):
    active = sum(profiles.values()) / len(profiles)
    ref = {
        axis: -frame[[p + "-" + axis for p in profiles]].mean(axis=1, skipna=False)
        for axis in AXES
    }
    out = pd.concat([active, pd.DataFrame(ref)], axis=1, join="inner")
    if not (
        out.index.is_unique and len(out.columns) == 12 and np.isfinite(out).all().all()
    ):
        raise ValueError("Expected eight predictions and four references")
    return out


def compare(raw, tables):
    complete = raw.loc[raw.X.gt(0)]
    genes = complete.index
    for t in tables.values():
        genes = genes.intersection(t.index)
    if not {"MAPT", "HSPB1"} <= set(genes):
        raise ValueError("Key proteins absent")
    rows = []
    for norm in ["median", "quantile"]:
        for omit in ["none", *MAIN]:
            # Learn the normalization anew after deleting each channel.
            x = normalize(
                complete if omit == "none" else complete.drop(columns=omit), norm
            )
            for drop in [False, True]:
                g = genes.drop(["MAPT", "HSPB1"]) if drop else genes
                y = unit(readout(x.loc[g]))
                for layer, t in tables.items():
                    scores = unit(t.loc[g].to_numpy()).T @ y
                    for pred, z in zip(t, scores, strict=True):
                        rows.append(
                            {
                                "normalization": norm,
                                "omitted": omit,
                                "without_targets": drop,
                                "layer": layer,
                                "genes": len(g),
                                "predictor": pred,
                                "treated": z[0],
                                "treated_control": z[1],
                                "interaction": z[2],
                                "disease_to_control": z[3],
                            }
                        )
    return pd.DataFrame(rows)


def check_scores(scored):
    groups = ["peptides", "normalization", "omitted", "without_targets", "layer"]
    rows = []
    for entries, z in scored.groupby(groups, sort=False):
        ref = z.set_index("predictor", verify_integrity=True)
        h = ref.loc[HIGH_ROW]
        other = ref.loc[OTHERS].treated
        lo = ref.loc[LOW_ROW]
        passes = (h.treated > max(0.0, other.max(), h.treated_control)) and (
            h.interaction > 0
        )
        rows.append(
            dict(
                zip(groups, entries, strict=True),
                genes=h.genes,
                high=h.treated,
                high_control=h.treated_control,
                high_interaction=h.interaction,
                strongest=other.idxmax(),
                baseline=other.max(),
                margin=h.treated - other.max(),
                low=lo.treated,
                high_pass=bool(passes),
                low_positive=bool(lo.treated > 0),
            )
        )
    return pd.DataFrame(rows)


def gates(hits, records, gaps, details, checks):
    results = []

    def add(test, successes):
        b = np.asarray(successes, dtype=bool)
        if b.size == 0:
            raise ValueError(test)
        results.append(
            {"test": test, "met": b.sum(), "required": b.size, "passed": b.all()}
        )

    exact = hits.groupby(["group", "profile"]).agg(
        correct=("exact", "sum"), candidates=("options", "first"), n=("exact", "size")
    )
    for group in ["all", *DRUGS, *(k + "_ends" for k in DRUGS)]:
        s = exact.loc[group]
        assert len(s) == len(FOLDS)
        add("recovery_" + group, s.correct * s.candidates > s.n)
    distances = pd.DataFrame(records).dropna(subset=["above_noise"])
    assert len(distances) == 72 and len(gaps) == 18
    add(
        "exposure_above_blank_noise",
        distances.groupby("exposure").above_noise.sum() >= 6,
    )
    add(
        "dose_span_above_blank_noise",
        pd.DataFrame(gaps).groupby("name").above.sum() >= 6,
    )
    add("high_beats_references", checks.high_pass)
    add("low_matches_treatment", checks.low_positive)
    for axis in ["direct", "conditional"]:
        x = details.loc[(details.exposure == LOW_ROW) & (details.axis == axis)]
        add("low_toward_control_" + axis, x.cosine > 0)
    return pd.DataFrame(results)


def drug_order(estimates):
    at_one = estimates[estimates.exposure.str.endswith("@1")]
    rows = at_one.pivot(
        index=["layer", "axis"], columns="exposure", values="cosine"
    ).reset_index()
    rows["advantage"] = rows["losmapimod@1"] - rows["neflamapimod@1"]
    rows["rat_order"] = rows.advantage > 0
    return rows


def score_archive(folder, by, frame):
    tables = {k: references(p, frame) for k, p in means(by)}
    scored = []
    for peptide, (raw, meta) in sheets(folder):
        r = compare(raw, tables)
        print(peptide, meta["positive_treated_control"], r.genes.max(), flush=True)
        scored.append(r.assign(peptides=peptide))
    out = pd.concat(scored, ignore_index=True)
    if len(out) != 2 * 2 * 10 * 2 * (1 + len(SEEDS) + len(FOLDS)) * 12:
        raise ValueError("Missing analysis")
    return out, check_scores(out)


def main(args):
    verify()
    sd = snapshot()
    plan(sd, False)
    by, records, gaps = replay(sd)
    hits = recovery(by)
    frame = pd.read_csv(MODELS / "recon_vectors.csv.gz", index_col="gene")
    details, estimates = disease(by, frame)
    for name, df in [
        ("retrieval", hits),
        ("draw_quality", records),
        ("dose_noise", gaps),
        ("directions", details),
        ("estimates", estimates),
    ]:
        save(name, df, False)
    scored, checks = score_archive(args.folder, by, frame)
    decision = gates(hits, records, gaps, details, checks)
    full = checks.loc[
        (checks.layer == "all") & ~checks.without_targets & checks.omitted.eq("none")
    ]
    for name, df in [
        ("protein_cosines", scored),
        ("comparisons", checks),
        ("rat_order", drug_order(estimates)),
        ("decision", decision),
    ]:
        save(name, df, args.write)
    print(full.to_string(index=False))
    print(decision.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
