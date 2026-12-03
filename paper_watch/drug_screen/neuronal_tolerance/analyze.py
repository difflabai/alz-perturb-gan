"""Audit measured neuronal injury by sample and join the frozen FDA cohorts."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem

from sources import HERE, sha

sys.path.insert(0, str(HERE.parent))
from structures import parent_structure

PAIRS = {
    "glutamatergic cortical": (3069, 3070),
    "GABAergic cortical": (3166, 3167),
    "peripheral": (2545, 2547),
}
CLASSES = ["both", "neurite only", "cell health only", "neither", "unknown"]


def resolve(row):
    if not row.smiles or not row.inchiKey:
        return "", "missing structure or reference key"
    mol = Chem.MolFromSmiles(row.smiles)
    if mol is None or Chem.MolToInchiKey(mol) != row.inchiKey:
        return "", "reference key mismatch or unparseable structure"
    parent = parent_structure(row.smiles)
    return (parent, "included") if parent else ("", "no single organic parent")


def paired(system, curves, first, second):
    keys = ["dtxsid", "sample"]
    s = curves[curves.aeid.eq(first)].drop(columns="aeid")
    h = curves[curves.aeid.eq(second)].drop(columns="aeid")
    pairs = s.merge(
        h, on=keys, how="outer", suffixes=("_neurite", "_cell"), validate="one_to_one"
    )
    measured = pairs.hit_neurite.notna() & pairs.hit_cell.notna()
    active = {}
    for endpoint in ("neurite", "cell"):
        hit, top = pairs[f"hit_{endpoint}"], pairs[f"top_{endpoint}"]
        if (hit.ge(0.9) & (top.isna() | top.ge(0))).any():
            raise ValueError(
                "An active curve has missing direction or gain of signal; inspect before calling injury"
            )
        active[endpoint] = hit.ge(0.9)
        pairs[f"subthreshold_positive_{endpoint}"] = hit.gt(0) & hit.lt(0.9)
    joint = active["neurite"] & active["cell"]
    pairs["pattern"] = np.select(
        [~measured, joint, active["neurite"], active["cell"]],
        ["unknown", "both", "neurite only", "cell health only"],
        default="neither",
    )
    valid_ratio = joint & pairs.acc_uM_cell.gt(0) & pairs.acc_uM_neurite.gt(0)
    pairs["cell_to_neurite_acc"] = (pairs.acc_uM_cell / pairs.acc_uM_neurite).where(
        valid_ratio
    )
    pairs["both_accs_in_range"] = (
        valid_ratio
        & pairs.acc_uM_neurite.between(pairs.min_uM_neurite, pairs.max_uM_neurite)
        & pairs.acc_uM_cell.between(pairs.min_uM_cell, pairs.max_uM_cell)
    )
    pairs["system"] = system
    return pairs


def summary(frame):
    valid_ratio = frame.cell_to_neurite_acc
    return {
        "samples": len(frame),
        "substance_ids": frame.dtxsid.nunique(),
        "paired_with_calls": int(frame.pattern.ne("unknown").sum()),
        "patterns": {
            pattern: int(frame.pattern.eq(pattern).sum()) for pattern in CLASSES
        },
        "both_active_ratio_available": int(valid_ratio.notna().sum()),
        "neurite_acc_at_least_3x_earlier": int(valid_ratio.ge(3).sum()),
        "neurite_acc_at_least_10x_earlier": int(valid_ratio.ge(10).sum()),
        "neurite_acc_at_least_3x_earlier_both_accs_in_range": int(
            (valid_ratio.ge(3) & frame.both_accs_in_range).sum()
        ),
    }


def run(root, output):
    manifest = json.loads((HERE / "source_manifest.json").read_text())
    for filename, digest in manifest["snapshot_sha256"].items():
        if sha(HERE / filename) != digest:
            raise ValueError(f"Snapshot digest mismatch for {filename}")
    curves = pd.read_csv(HERE / "curve_snapshot.csv.gz", dtype={"sample": str})
    ids = pd.read_csv(HERE / "identity_snapshot.csv", keep_default_na=False)
    ids[["parent", "reason"]] = [resolve(row) for row in ids.itertuples()]
    pairs = pd.concat(
        [paired(name, curves, *aeids) for name, aeids in PAIRS.items()],
        ignore_index=True,
    )
    pairs = pairs.merge(
        ids[["dtxsid", "parent", "preferredName"]], on="dtxsid", validate="many_to_one"
    )
    valid = pairs.loc[pairs.parent.ne("") & pairs.pattern.ne("unknown")]
    files = {}

    def read(path):
        files[path] = sha(root / path)
        return pd.read_csv(root / path, keep_default_na=False)

    registry = read("market/identity_audit.csv")
    oral = registry[registry.status.eq("included")]
    other = read("amyloid/additional_identity_audit.csv").query("status == 'included'")
    novel_routes = other[~other.parent.isin(oral.parent)]
    selected = read("market/predictions.csv")
    tau = read("market/measured_hits.csv")
    amyloid = read("amyloid/market_results.csv")
    amyloid_other = read("amyloid/additional_market_results.csv")
    injury_top = read("injury_screen/shortlist.csv")
    injury_ids = read("injury_screen/identity.csv")
    injury = injury_top.merge(
        injury_ids[["source_name", "parent"]],
        left_on="condition",
        right_on="source_name",
        validate="one_to_one",
        how="left",
    )
    if injury.parent.isna().any() or injury.parent.eq("").any():
        raise ValueError("An injury shortlist parent could not be matched")
    primary = selected[
        selected.group.eq("unseen, no direct family link")
        & selected.within_group_rank.le(5)
    ]
    groups = {
        "all oral": oral,
        "additional, nonoral-only parents": novel_routes,
        "all previously unseen oral": selected,
        "primary five unseen oral": primary,
        "measured tau and ATP hits": tau,
        "repeated tau and ATP hits": tau[tau.confirmation_repeat_positive.eq("True")],
        "oral amyloid primary hits": amyloid,
        "additional-route amyloid primary hits": amyloid_other,
        "three-endpoint injury passes": injury,
    }
    coverage = {}
    for name, group in groups.items():
        matched = valid[valid.parent.isin(group.parent)]
        total = group.parent.nunique()
        coverage[name] = {
            "eligible_parents": total,
            "paired_parents": matched.parent.nunique(),
            "without_exact_paired_record": total - matched.parent.nunique(),
            "paired_parents_by_system": {
                system: matched[matched.system.eq(system)].parent.nunique()
                for system in PAIRS
            },
        }
    names = (
        pd.concat([oral, novel_routes])
        .groupby("parent")
        .ingredient.agg(lambda x: " | ".join(sorted(set(x))))
        .rename("ingredients")
    )
    matches = pairs.merge(names, on="parent", validate="many_to_one")
    for name, group in groups.items():
        matches[name] = matches.parent.isin(group.parent)
    endpoints = [
        "curve_id",
        "hit",
        "acc_uM",
        "cutoff",
        "top",
        "min_uM",
        "max_uM",
        "flags",
        "subthreshold_positive",
    ]
    columns = [
        "ingredients",
        "parent",
        "dtxsid",
        "preferredName",
        "sample",
        "system",
        "pattern",
        "cell_to_neurite_acc",
        "both_accs_in_range",
    ]
    columns += [
        f"{field}_{role}" for role in ("neurite", "cell") for field in endpoints
    ]
    columns += list(groups)
    output.mkdir(exist_ok=True, parents=True)
    matches[columns].sort_values(["ingredients", "system", "sample"]).to_csv(
        output / "market_matches.csv", index=False
    )
    # These leads were defined by an independent tau/ATP retest.
    focus = matches[matches["repeated tau and ATP hits"]]
    focus_curves = curves[
        curves.curve_id.isin(pd.concat([focus.curve_id_neurite, focus.curve_id_cell]))
    ].merge(
        focus[["dtxsid", "ingredients"]].drop_duplicates(),
        on="dtxsid",
        validate="many_to_one",
    )
    obs = []
    for row in focus_curves.itertuples():
        for concentration, response in zip(
            row.concentrations_uM.split("|"),
            row.normalized_responses_pct.split("|"),
            strict=True,
        ):
            obs.append(
                (
                    row.ingredients,
                    row.dtxsid,
                    row.sample,
                    row.aeid,
                    float(concentration),
                    float(response),
                )
            )
    raw = pd.DataFrame(
        obs,
        columns=[
            "ingredients",
            "dtxsid",
            "sample",
            "aeid",
            "nominal_uM",
            "response_pct",
        ],
    )
    medians = (
        raw.groupby(["ingredients", "dtxsid", "sample", "aeid", "nominal_uM"])
        .response_pct.agg(["count", "median", "min", "max"])
        .reset_index()
    )
    medians.to_csv(output / "tau_retest_dose_medians.csv", index=False)
    # Plot the one documented overlap in the frozen retested oral tau panel.
    case = medians[medians.dtxsid.eq("DTXSID6044303")]
    fig, ax = plt.subplots(figsize=(7.1, 3.9), layout="constrained")
    for aeid, name, color in [
        (3069, "Neurite length per neuron", "#934719"),
        (3070, "Neuron count", "#156280"),
    ]:
        series = case[case.aeid.eq(aeid)]
        if series.empty:
            raise ValueError("Missing archived atorvastatin curve")
        ax.vlines(
            series.nominal_uM,
            series["min"],
            series["max"],
            linewidth=1.2,
            alpha=0.5,
            color=color,
        )
        ax.plot(
            series.nominal_uM,
            series["median"],
            "o-",
            markersize=4,
            color=color,
            label=name,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Nominal atorvastatin calcium in culture (µM)")
    ax.set_ylabel("Change relative to control (%)")
    ax.set_title("Human cortical glutamatergic neurons, 48-hour exposure", fontsize=12)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(output / "atorvastatin.png", dpi=160)
    plt.close(fig)
    ids[["dtxsid", "parent", "reason"]].to_csv(
        output / "identity_audit.csv", index=False
    )
    report = {
        "source_curves": len(curves),
        "normalized_observations": int(
            curves.normalized_responses_pct.str.count(r"\|").add(1).sum()
        ),
        "substances": ids.dtxsid.nunique(),
        "parent_resolution": ids.reason.value_counts().to_dict(),
        "distinct_verified_parents": ids[ids.parent.ne("")].parent.nunique(),
        "systems": {
            system: summary(frame) for system, frame in pairs.groupby("system")
        },
        "registry_coverage": coverage,
        "cohort_input_sha256": files,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(run(args.screen, args.output), indent=2))
