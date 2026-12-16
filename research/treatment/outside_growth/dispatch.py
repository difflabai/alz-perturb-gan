"""Create the comparison table from saved results. Keep the experimental unit visible."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from archive_io import BASE, check_lock, emit, read, study
from bridge import ratio
from same_cells import blocks, groups

SITES = {"copd": ("A549", "LUNG"), "osteo": ("THP1", "BONE"), "alz": ("NPC", "NEURON")}
PRIMARY = "earlier screens"


def designs():
    v = read("selected.csv.gz")
    available = v[(v.scope == PRIMARY) & (v.tolerance == 1.25)]
    base = available[available.version == "all"].copy()
    strict = available[available.version == "strict"].copy()
    if not set(strict.key) <= set(base.key):
        raise ValueError("separate strict list requires reporting")
    # Prefer an exact chemical, analytical pass and linked wells for the public table.
    return pd.concat([strict, base]).drop_duplicates("key").sort_values("name")


def matched_levels(k, h, l, related):
    r = related[related.key == k]
    return r[r.level.map(lambda x: min(ratio(x, h), ratio(x, l)) <= 2).astype(bool)]


def other_data(opts):
    # Check every related tissue, including observations outside the primary study.
    tissue = read("related.csv.gz")
    tissue = tissue[tissue.version == "all"]
    selected = opts[["name", "key", "high", "low"]]
    candidates = read("menu.csv.gz")
    candidates = candidates[candidates.qualifies & candidates.origin.eq("Sanger")]
    proposals = read("plans.csv").rename(columns={"high_uM": "high", "low_uM": "low"})
    records = []
    for tag, frame in [
        ("paired", selected),
        ("Sanger", candidates),
        ("original", proposals),
    ]:
        for r in frame[["name", "key", "high", "low"]].drop_duplicates().itertuples():
            t = matched_levels(r.key, r.high, r.low, tissue)
            for q in t.itertuples(index=False):
                records.append(
                    dict(
                        plan=tag,
                        name=r.name,
                        high_uM=r.high,
                        low_uM=r.low,
                        **q._asdict(),
                    )
                )
    return pd.DataFrame(
        records, columns=["plan", "name", "high_uM", "low_uM", *tissue.columns]
    )


def one_site():
    check_lock()
    opts = designs()
    variants = read("selected.csv.gz")
    baseline = variants[
        (variants.tolerance == 1.25)
        & (variants.version == "all")
        & (variants.scope == PRIMARY)
    ]
    locked = read("experiments.csv")
    if not set(opts.key) == set(locked.loc[locked.same_test, "key"]):
        raise ValueError("mismatched table")
    take = opts.set_index("key")
    if not take.index.is_unique:
        raise ValueError("one pair per drug")
    cell = SITES[study()][0]
    picks = json.loads(
        (BASE.parent.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if len(picks) != 33 or any(
        len(set(p)) != len(p) or len(p) != 10 for p in picks.values()
    ):
        raise ValueError("earlier rankings")
    choices = read("../parent_levels/choices.csv").set_index("key")
    maps = read("../extended/enrolled.csv")
    ids = maps[maps.group.isin(["added", "original"])].set_index("key").inchikey
    other = other_data(opts)
    all_tests = read("menu.csv.gz")
    sg = all_tests[(all_tests.origin == "Sanger") & all_tests.qualifies]
    rows = []
    for r in locked.itertuples():
        k = r.key
        names = [m for m, lst in picks.items() if k in lst]
        if len(names) != (choices.loc[k, "in_lists"] if k in choices.index else 0):
            raise ValueError("methods")
        common = {
            "study": study(),
            "cell": cell,
            "key": k,
            "name": r.name,
            "inchikey": ids.loc[k],
            "gene_readings_needed": 2,
            "original_high_uM": r.original_high,
            "original_low_uM": r.original_low,
            "original_still_fits": r.original_still_fits,
            "original_same_test": r.original_same_test,
            "other_growth_pair": r.other_growth_pair,
            "sanger_pair": r.sanger_pair,
            "same_test": r.same_test,
            "strict": False,
            "top_tens": "|".join(names),
        }
        t = other[other.key == k]
        cautions = t[t.flag.eq(True)]
        common["tissue_caution"] = "|".join(sorted(set(cautions.panel)))
        common["related_levels"] = len(t[["aeid", "level"]].drop_duplicates())
        if k in take.index:
            y = take.loc[k]
            old = baseline[baseline.key == k].iloc[0]
            if y.warning or y.warnings or y.high_line_warnings or y.low_line_warnings:
                raise ValueError("include warning before publishing")
            common.update(
                strict=y.version == "strict",
                changed=not y.prior,
                strict_reselection=(y.high, y.low) != (old.high, old.low),
                high_uM=y.high,
                low_uM=y.low,
                screen=y.tests_fit,
                matched_high_uM=y.at_high,
                matched_low_uM=y.at_low,
                max_ratio=y.worst_ratio,
                common_lines=y.common_lines,
                common_assays=y.common_assays,
                high_activity=y.high_activity,
                low_activity=y.low_activity,
                high_line_warnings=y.high_line_warnings,
                low_line_warnings=y.low_line_warnings,
                early_free_uM=y.active_low,
                lowest_group_uM=y.smallest,
                design_limit_uM=y.design_limit,
                additional_groups=y.additional_groups,
            )
            status = (
                "exact and reviewed" if common["strict"] else "limited documentation"
            )
        elif pd.isna(r.original_high):
            u = sg[sg.key == k]
            pairs = u[["high", "low"]].drop_duplicates()
            if len(pairs) != 1:
                raise ValueError("ambiguous new pair")
            common.update(
                high_uM=pairs.high.iloc[0],
                low_uM=pairs.low.iloc[0],
                screen="|".join(u.screens),
                early_free_uM=u.active_low.iloc[0],
                design_limit_uM=u.design_limit.iloc[0],
                additional_groups=u.additional_groups.iloc[0],
            )
            status = "Sanger only"
        elif not r.original_still_fits:
            status = "change levels" if r.other_growth_pair else "depends on study"
        else:
            status = "earlier screen only"
        common["status"] = status
        rows.append(common)
    output = pd.DataFrame(rows)
    output["model_count"] = output.top_tens.map(lambda s: len(s.split("|")) if s else 0)
    return output, other


def details(data):
    out = []
    for mode, grid in groups():
        for r in data[data.same_test].itertuples():
            if r.strict != (mode == "strict"):
                continue
            top = blocks(grid[r.key], r.high_uM, r.low_uM, r.design_limit_uM, 1.25)[0]
            if (top.high, top.low) != (r.matched_high_uM, r.matched_low_uM):
                raise ValueError("different levels")
            out.extend(
                dict(
                    study=study(),
                    key=r.key,
                    name=r.name,
                    version=mode,
                    high_uM=top.high,
                    low_uM=top.low,
                    **row,
                )
                for row in top.rows
            )
    return pd.DataFrame(out).sort_values(["name", "cell"], ignore_index=True)


def joint(check):
    rows = []
    for d, (cell, var) in SITES.items():
        site = Path(os.environ[var]).resolve() / "research/treatment/outside_growth"
        t = read(site / "next.csv")
        if (
            t.key.duplicated().any()
            or not t.study.eq(d).all()
            or not t.cell.eq(cell).all()
        ):
            raise ValueError("unit")
        rows.append(t)
    all_sites = pd.concat(rows, ignore_index=True)
    if all_sites.groupby("key").inchikey.nunique().ne(1).any():
        raise ValueError("identity")
    tasks = all_sites[all_sites.same_test].copy()
    tasks["same_levels_in"] = tasks.groupby(
        ["key", "high_uM", "low_uM"]
    ).study.transform("|".join)
    tasks = tasks.sort_values(
        ["strict", "name", "study"], ascending=[False, True, True], ignore_index=True
    )
    print(
        len(tasks),
        tasks.key.nunique(),
        "screen matches",
        len(tasks[tasks.strict]),
        "strict",
    )
    emit("three_studies.csv", tasks, check)


def run(check):
    data, other = one_site()
    emit("next.csv", data, check)
    emit("next_lines.csv", details(data), check)
    if not other.empty:
        emit("tissue.csv", other, check)
    elif (BASE / "tissue.csv").exists():
        raise ValueError("unexpected tissue records")
    print(data.groupby("status").size())
    print(other[other.flag.eq(True)].name.unique())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--joint", action="store_true")
    a = ap.parse_args()
    if a.joint:
        joint(not a.write)
    else:
        run(not a.write)
