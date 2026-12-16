"""Show the most permissive count, preserving a separate ledger of all exclusions."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import KEY, output, read
from validate import check_lock

METHODS = [
    "Linear",
    "Technical",
    "Stack",
    "CellGemma",
    "Precision check",
    "Precision check repeat",
]


def pair(t):
    if t.empty:
        return None, None
    a = t.sort_values("pert_dose", ascending=False)
    b = a[a.pert_dose * 2 <= a.pert_dose.iloc[0]]
    return (a.iloc[0], b.iloc[0]) if len(b) else (a.iloc[0], None)


def export(check):
    rows = []
    for d, env in zip(
        ["copd", "osteo", "alz"], ["LUNG", "BONE", "NEURON"], strict=True
    ):
        t = Path(os.environ[env]) / "research/treatment/individual_wells"
        p = read(t / "open_levels.csv")
        p = p[["key", "level", "plates", "direct", "particle", "growth"]].rename(
            columns={
                "level": "pert_dose",
                "particle": "separate",
                "plates": "available",
            }
        )
        cuts = read(t / "cutoffs.csv").set_index("view").cutoff
        p["study"] = d
        p["cutoff"] = cuts["direct"]
        p["pg_cutoff"] = cuts["separate"]
        rows.append(p)
    output("earlier.csv", pd.concat(rows, ignore_index=True), check)


def joined():
    drugs = read("peaks.csv")
    drugs = drugs[drugs.result.eq("Too little data")].copy()
    t = read("earlier.csv")
    u = read("sensitivity.csv.gz").merge(drugs, on=["study", "key"], validate="m:1")
    u = u[
        u.pert_dose.le(u.free_peak_min_uM) & u.reference.ne("total upper bound")
    ].copy()
    x = read("predictions_100.csv.gz")
    u = u.merge(x[KEY + METHODS], on=KEY, how="left", validate="1:1")
    if u[METHODS].isna().any().any():
        raise ValueError("Unscored input")
    full = t.merge(
        u[
            KEY
            + [
                "all_direct",
                "all_separate",
                "n_flags",
                "available",
                "growth",
                "cutoff",
                "pg_cutoff",
                "flag_direct",
                "flag_separate",
                "consistent",
                *METHODS,
            ]
        ],
        how="outer",
        on=KEY,
        validate="1:1",
        indicator=True,
        suffixes=("", "_all"),
    )
    both = full._merge.eq("both")
    for col in ["available", "growth", "cutoff", "pg_cutoff"]:
        if not full.loc[both, col].eq(full.loc[both, col + "_all"]).all():
            raise ValueError(col)
        full[col] = full[col].fillna(full.pop(col + "_all"))
    if not full.available.eq(0).equals(full._merge.eq("right_only")):
        raise ValueError("Extra read with passing plate")
    full["n_flags"] = full.n_flags.fillna(0).astype(int)
    full["total"] = full.n_flags + full.available
    full["sensitivity"] = full.all_direct.fillna(full.direct)
    full["particle"] = full.all_separate.fillna(full.separate)
    full["positive"] = full.sensitivity.gt(full.cutoff)
    full["pg_positive"] = full.particle.gt(full.pg_cutoff)
    full = full.drop(columns=["_merge", "all_direct", "all_separate"])
    full = full.merge(drugs, on=["study", "key"], how="left", validate="m:1")
    if (
        not full.pert_dose.le(full.free_peak_min_uM).all()
        or full.reference.eq("total upper bound").any()
    ):
        raise ValueError("Exposure")
    return drugs, full.sort_values(KEY).reset_index(drop=True)


def audit(check):
    check_lock()
    drugs, full = joined()
    output("open.csv", full, check)
    result = []
    pairs = []
    plate = read("plates.csv.gz")
    filtered = plate.merge(full[KEY + ["cutoff", "pg_cutoff"]], on=KEY, validate="m:1")
    for r in drugs.itertuples():
        study, key = r.study, r.key
        p = full[(full.study == study) & (full.key == key)]
        a = p[p.available > 0]
        f = p[p.n_flags > 0]
        q = filtered[(filtered.study == study) & (filtered.key == key)]
        item = {
            "study": study,
            "key": key,
            "name": r.name,
            "reference": r.reference,
            "free_peak_min_uM": r.free_peak_min_uM,
            "usable_levels": len(a),
            "flagged_plates": len(q),
            "flagged_above": int(q.flag_direct.gt(q.cutoff).sum()),
            "flagged_levels": len(f),
            "only_flagged": int(p.available.eq(0).sum()),
            "usable_above": int(a.direct.gt(a.cutoff).sum()),
            "combined_above": int(p.positive.sum()),
            "flagged_and_combined_above": int(f.positive.sum()),
            "generated_above": int(p.pg_positive.sum()),
        }
        for name, group in [
            ("usable", a),
            ("usable_repeat", a[a.available >= 2]),
            ("all", p),
            ("multiple", p[p.total >= 2]),
        ]:
            h, l = pair(group)
            item[name + "_pair"] = int(l is not None)
            item[name + "_gene"] = np.nan
            if l is None:
                continue
            good = name.startswith("usable")
            gene = (
                bool(h.direct > h.cutoff and l.direct > l.cutoff)
                if good
                else bool(h.positive and l.positive)
            )
            pg = (
                bool(h.separate > h.pg_cutoff and l.separate > l.pg_cutoff)
                if good
                else bool(h.pg_positive and l.pg_positive)
            )
            item[name + "_gene"] = int(gene)
            evidence = {h.growth, l.growth}
            pairs.append(
                {
                    "study": study,
                    "key": key,
                    "name": r.name,
                    "rule": name,
                    "high": h.pert_dose,
                    "low": l.pert_dose,
                    "passing_high": int(h.available),
                    "passing_low": int(l.available),
                    "flagged_high": int(h.n_flags),
                    "flagged_low": int(l.n_flags),
                    "gene": int(gene),
                    "generated": int(pg),
                    "growth": "warning"
                    if "warning" in evidence
                    else ("clear" if evidence == {"clear"} else "unknown"),
                }
            )
        result.append(item)
    audit = pd.DataFrame(result)
    t = pd.DataFrame(pairs)
    output("impact.csv", audit, check)
    output("pairs.csv", t, check)
    summary = []
    for d, g in audit.groupby("study"):
        b = t[(t.study == d) & t.rule.eq("all")]
        info = (
            g.drop(columns=["key", "name", "study", "reference", "free_peak_min_uM"])
            .sum()
            .astype(int)
            .to_dict()
        )
        info.update(
            {
                "study": d,
                "open": len(g),
                "medicines": int(g.flagged_levels.gt(0).sum()),
                "extra": int(g.only_flagged.gt(0).sum()),
                "new_pairs": int((g.all_pair > g.usable_pair).sum()),
                "clear_growth": int(b.growth.eq("clear").sum()),
                "generated_pair": int(b.generated.sum()),
            }
        )
        summary.append(info)
    overview = (
        pd.DataFrame(summary)
        .set_index("study")
        .loc[["copd", "osteo", "alz"]]
        .reset_index()
    )
    output("impact_summary.csv", overview, check)
    print(
        overview[
            [
                "study",
                "open",
                "medicines",
                "only_flagged",
                "usable_pair",
                "all_pair",
                "multiple_pair",
                "all_gene",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.collect:
        export(a.check)
    audit(a.check)
