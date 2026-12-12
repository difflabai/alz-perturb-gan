"""How often do two human assays annotated to one receptor flag the same drug?"""

import argparse
from pathlib import Path

import openpyxl
import pandas as pd

from match import adjudicate, read_cache
from secondary import CLINICAL, DIGEST, HERE, publish, verify

NAMES = ["losartan", "glipizide"]
JOBS = {"displacement": 15916, "binding": 3235, "antagonist": 5469, "agonist": 5470}


def source(folder):
    wb = openpyxl.load_workbook(
        verify(folder / CLINICAL, DIGEST), read_only=True, data_only=True
    )
    try:
        a = pd.DataFrame(
            wb["S Data 3"].iter_rows(min_row=4, max_col=15, values_only=True)
        )
        labels = a.set_index(2)
        h = labels.loc[labels[12] == "Human (Homo sapiens)"]
        binding = h.loc[h[3].str.contains("binding", case=False) | h[5].eq("Binding")]
        assert len(h) == 157 and set(h.loc[h[9] == "CNR1", 1]) == set(JOBS.values())
        data = []
        for row in wb["S Data 1"].iter_rows(min_row=4, values_only=True):
            if row[1] in NAMES and row[4] in JOBS.values():
                data.append(list(row[:16]) + [row[26]])
    finally:
        wb.close()
    names = [
        "id",
        "drug",
        "match",
        "source_key",
        "assay",
        "group",
        "name",
        "relation",
        "ac50_uM_or_bound",
        "used_curves",
        "curves",
        "DrugCentral_median",
        "ChEMBL_median",
        "commercial_median",
        "ChEMBL_single_pct",
        "commercial_single_pct",
        "source_row",
    ]
    return binding, pd.DataFrame(data, columns=names).astype({"group": int})


def overlap(a, b):
    assert a.source_key.is_unique and b.source_key.is_unique
    x = a.merge(
        b, on="source_key", suffixes=("_index", "_other"), validate="one_to_one"
    )
    valid = x.hit_index.notna() & x.hit_other.notna()
    aa = x.hit_index.eq(1)
    bb = x.hit_other.eq(1)
    ratio = x.ac50_other / x.ac50_index
    known = aa & x.op_index.eq("=")
    worst = ratio[known].max()
    return {
        "index_n": len(a),
        "other_n": len(b),
        "overlap": len(x),
        "decidable": valid.sum(),
        "index_active": int((valid & aa).sum()),
        "both_active": int((valid & aa & bb).sum()),
        "other_only": int((valid & bb & ~aa).sum()),
        "index_only": int((valid & aa & ~bb).sum()),
        "neither": int((valid & ~aa & ~bb).sum()),
        "worst_point_or_bound": worst,
        "over_1000_ratio": int((ratio[known] > 1000).sum()),
    }


def run(folder):
    binding, examples = source(folder)
    d = read_cache(folder, "assays")
    raw = d.loc[d.assay_id.isin(JOBS.values()) & d.source_key.notna()].copy()
    raw["hit"] = adjudicate(raw.op, raw.ac50, 1.0)
    raw_ids = {k: raw.loc[raw.assay_id == j] for k, j in JOBS.items()}
    extra = pd.DataFrame(
        [
            {"other": k, **overlap(raw_ids["displacement"], z)}
            for k, z in raw_ids.items()
            if k != "displacement"
        ]
    )
    named = raw.loc[
        raw.name.isin(["imipramine", "candesartan cilexetil", "candesartan"]),
        ["name", "source_key", "preferred", "label", "op", "ac50"],
    ]
    d = d.loc[d.preferred & d.source_key.notna()].copy()
    assert (d.op == "=").any()
    d["hit"] = adjudicate(d.op, d.ac50, 1.0)
    info = []
    pairs = []
    refs = []
    for exact, x in [(False, d), (True, d.loc[d.match == "exact"])]:
        for gene, f in binding.groupby(9):
            if len(f) < 2:
                continue
            assert len(f) == 2
            a, b = f.index
            for first, next_ in [(a, b), (b, a)]:
                s = x[x.label.eq(first)]
                t = x[x.label.eq(next_)]
                pairs.append(
                    {
                        "gene": gene,
                        "exact": exact,
                        "index": first,
                        "other": next_,
                        **overlap(s, t),
                    }
                )
        ids = {key: x.loc[x.assay_id.eq(idx)] for key, idx in JOBS.items()}
        for label, y in ids.items():
            if label != "displacement":
                info.append(
                    {"exact": exact, "other": label, **overlap(ids["displacement"], y)}
                )
        if exact:
            continue
        linked = ids["displacement"][["name", "source_key", "op", "ac50", "hit"]].copy()
        linked = linked.loc[linked.hit.eq(1)].drop(columns=["hit"])
        for label, y in ids.items():
            if label == "displacement":
                continue
            rhs = y[["source_key", "op", "ac50", "hit"]].rename(
                columns={k: label + "_" + k for k in ["op", "ac50", "hit"]}
            )
            linked = linked.merge(
                rhs, on="source_key", how="left", validate="one_to_one"
            )
            linked[label + "_ratio"] = linked[label + "_ac50"] / linked.ac50
        refs = linked.sort_values(["ac50", "name"])
    f = pd.read_csv(HERE / "forecast.csv")
    k = refs.loc[refs.name == "losartan", "source_key"].item()[:14]
    ranks = []
    for method in ["kernel", "nearest", "prevalence"]:
        z = f.loc[
            (f.split == "ordinary") & (f.fraction == 1) & (f.key == k)
        ].sort_values([method, "label"], ascending=[False, True])
        for j, r in enumerate(z.itertuples(), 1):
            if r.label.startswith("CNR1 "):
                ranks.append(
                    {
                        "method": method,
                        "assay": r.label,
                        "rank": j,
                        "eligible": len(z),
                        "score": getattr(r, method),
                    }
                )
    return {
        "binding_pairs": pd.DataFrame(pairs),
        "cannabinoid": pd.DataFrame(info),
        "displacement": refs,
        "source_controls": examples,
        "including_nonpreferred": extra,
        "additional_matches": named,
        "cannabinoid_rank": pd.DataFrame(ranks),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    out = run(args.folder)
    print(out["cannabinoid"].round(2).to_string(index=False))
    print(
        out["displacement"][
            ["name", "ac50", "binding_ac50", "antagonist_ac50", "agonist_ac50"]
        ].to_string(index=False)
    )
    publish(out, args.write)
