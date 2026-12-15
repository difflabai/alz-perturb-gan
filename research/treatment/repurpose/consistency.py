"""Post hoc checks on individual concentrations and shared mechanisms."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from followup import profiles, read
from measurements import HERE, opposition

SOURCE_HASHES = {
    "drug_molecule": [
        "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
    ],
    "drug_mechanism_of_action": [
        "8484accd3383837e0eaac2164eed89991daf58dc93f0a599072fb7e5ef4f6c28"
    ],
    "target": [
        "80186f1c9919d5d1351f009253480fad93b3bb3e2de506d8948ed2126ac48cab",
        "a777ec38d5fbf6e6475d85158141c0a01f2c32cadc7f8769256eaab6e034e702",
        "3621b2510eb3f9da9b533f40559b4f4de390fffc57935726a2b0eebcc40aa028",
    ],
}


def table(root, name, columns):
    files = sorted((root / name).glob("*.parquet"))
    if [sha256(p.read_bytes()).hexdigest() for p in files] != SOURCE_HASHES[name]:
        raise ValueError(f"Changed Open Targets 26.09 source for {name}")
    return pd.concat(
        [pd.read_parquet(p, columns=columns) for p in files], ignore_index=True
    )


def mechanisms(targets, panel):
    drugs = table(targets, "drug_molecule", ["id", "parentId"])
    parent = drugs.parentId.fillna(drugs.id).set_axis(drugs.id)
    symbols = (
        table(targets, "target", ["id", "approvedSymbol"])
        .set_index("id")
        .approvedSymbol
    )
    m = table(
        targets, "drug_mechanism_of_action", ["chemblIds", "targets", "actionType"]
    )
    m = m.explode("chemblIds")
    m["key"] = m.chemblIds.map(parent)
    m = (
        m[m.key.isin(panel.key)]
        .explode("targets")
        .dropna(subset=["targets", "actionType"])
    )
    m = m[~m.actionType.isin(["UNKNOWN", ""])]
    m = m[["key", "targets", "actionType"]].drop_duplicates()
    m["gene"] = m.targets.map(symbols)
    links = (
        panel[["key", "name", "family", "target_call", "two_doses", "growth_10"]]
        .merge(m, on="key", how="left", validate="1:m")
        .sort_values(["key", "targets", "actionType"])
    )
    counts = []
    for (target, action), rows in links.groupby(["targets", "actionType"]):
        lower = rows[rows.two_doses != "unknown"]
        both = lower[lower.two_doses == "pass"]
        main = rows[rows.target_call == "pass"]
        counts.append(
            {
                "target": target,
                "gene": rows.gene.iloc[0],
                "action": action,
                "listed": len(rows),
                "families": rows.family.nunique(),
                "main": len(main),
                "growth_supported": int(main.growth_10.eq("clear").sum()),
                "tested_both": len(lower),
                "both_families": lower.family.nunique(),
                "passed_both": len(both),
                "passed_families": both.family.nunique(),
                "names": " | ".join(sorted(rows.name)),
                "hits_at_both": " | ".join(sorted(both.name)),
            }
        )
    return links, pd.DataFrame(counts).sort_values(
        ["passed_both", "main", "target", "action"],
        ascending=[False, False, True, True],
    )


def matching_levels(levels, series, cutoff):
    records = []
    for row in levels[levels.supported].itertuples():
        a = series[(series.key == row.key) & (series.pert_dose <= row.unbound)]
        ratios = np.maximum(a.pert_dose / row.pert_dose, row.pert_dose / a.pert_dose)
        for factor in [1.05, 1.1, 1.2]:
            z = a[ratios <= factor]
            if not z.pert_dose.eq(row.pert_dose).any():
                raise ValueError("No source series for passing level")
            passes = z.rna.gt(cutoff) & z.growth.eq("clear")
            records.append(
                {
                    "key": row.key,
                    "name": row.name,
                    "pert_dose": row.pert_dose,
                    "factor": factor,
                    "series": z.series.nunique(),
                    "n": len(z),
                    "passing": int(passes.sum()),
                    "minimum": z.rna.min(),
                    "maximum": z.rna.max(),
                    "consistent": z.series.nunique() >= 2 and passes.all(),
                    "sources": " | ".join(sorted(z.series.unique())),
                }
            )
    return pd.DataFrame(records)


def exposure(reach, bridge, trial, panel):
    m, frame = profiles(reach, bridge, trial["study"], panel.key)
    ref = read(HERE / "contrasts.csv.gz").set_index("gene")
    if not ref.index.equals(frame.columns):
        raise ValueError("Gene order changed")
    frame.index = pd.MultiIndex.from_frame(m[["key", "pert_dose"]])
    av = frame.groupby(level=[0, 1]).mean()
    pooled = pd.DataFrame(index=av.index)
    for col in ["direct", "separate"]:
        pooled[col] = opposition(av.to_numpy(), ref[col].to_numpy())
    known = read(HERE / "concentrations.csv")
    x = known[known.key.isin(panel.key)].merge(
        pooled.reset_index(),
        on=["key", "pert_dose"],
        how="outer",
        validate="1:1",
        indicator=True,
    )
    if not x._merge.eq("both").all():
        raise ValueError("Incomplete level coverage")
    np.testing.assert_allclose(x.score, x.direct, rtol=1e-8, atol=1e-11)
    cut = trial["cutoff"]
    x = x.drop(columns=["_merge", "direct"]).merge(
        panel[["key", "name", "pg_rank", "repeat_rank"]], on="key", validate="m:1"
    )
    x = x[x.pert_dose.le(x.unbound)].copy()
    x["supported"] = x.outcome.eq("pass") & x.growth.eq("clear")
    x["generated_supported"] = x.separate.gt(cut) & x.growth.eq("clear")
    return x, matching_levels(x, read(HERE / "series.csv.gz"), cut)


def run(args):
    trial = json.loads((HERE / "freeze.json").read_text())
    d = read(HERE / "assays.csv")
    listed = d[d.role == "listed"]
    a, b = mechanisms(args.targets, listed)
    x, y = exposure(args.reach, args.bridge, trial, listed)
    for name, df in [
        ("mechanisms", a),
        ("target_counts", b),
        ("in_range", x),
        ("nearby", y),
    ]:
        df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.17g")
    print(
        "annotated",
        a[a.targets.notna()].key.nunique(),
        "groups",
        len(b),
        "multiple",
        sum(b.tested_both >= 2),
    )
    print(
        "drugs",
        x.key.nunique(),
        "levels",
        len(x),
        "direct",
        sum(x.supported),
        "generated",
        sum(x.generated_supported),
        "shared",
        sum(x.supported & x.generated_supported),
    )
    print("cross-series", y.groupby("factor").consistent.sum().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "bridge", "reach"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
