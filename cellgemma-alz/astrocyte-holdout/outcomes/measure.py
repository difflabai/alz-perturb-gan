"""Apply DESIGN.md to the existing development panel and three public source files."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom, spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from run_test import (
    RELEASE_MD5,
    SIGNATURE,
    SIGNATURE_SHA,
    Counts,
    file_hash,
    split_controls,
    strings,
)

SHA = {
    "counts.csv.gz": "cf4b29e8acc215b8c697b6c10aff505028b698d7ea00b7cea4e5f4d3f4b3420c",
    "covariates.csv.gz": "b1792071bee9942f7cd18ef90fd350d611e06dd8a2d478b45f55c00d8b9896da",
}
PHENO = "PhenoScreen_MAGeCK-Counts.xlsx"


def grubman_pools(source):
    meta = pd.read_csv(source / "covariates.csv.gz", index_col=0)
    astro = meta.loc[meta["oupSample.cellType"] == "astro"].copy()
    astro["pool"] = astro.index.str.split("_", n=1).str[1]
    group = astro.groupby("pool")["oupSample.batchCond"]
    assert group.nunique().eq(1).all()
    cond = group.first()
    assert sorted(cond.value_counts()) == [3, 3]
    pools = sorted(cond.index)
    contrasts = []
    for counts in pd.read_csv(
        source / "counts.csv.gz",
        usecols=lambda x: x in astro.index or x == "Unnamed: 0",
        index_col=0,
        chunksize=200,
    ):
        assert set(counts.columns) == set(astro.index) and counts.index.is_unique
        contrasts.append(
            pd.DataFrame(
                {
                    p: counts.loc[:, astro.index[astro.pool == p]].sum(axis=1)
                    for p in pools
                }
            )
        )
    total = pd.concat(contrasts)
    assert total.index.is_unique
    log = np.log1p(1e4 * total / total.sum(axis=0))
    diagnosis = cond.loc[log.columns].to_numpy()
    assert set(diagnosis) == {"AD", "ct"}
    return (
        log,
        cond,
        {
            "astrocytes_per_pool": {
                k: int(v) for k, v in astro.pool.value_counts().items()
            },
            "diagnosis_per_pool": cond.to_dict(),
            "deposited_genes": len(log),
        },
    )


def disease_contrast(pools, groups):
    return pools.loc[:, groups[groups == "AD"].index].mean(axis=1) - pools.loc[
        :, groups[groups == "ct"].index
    ].mean(axis=1)


def bulk_by_guide(f, dev, support):
    genes = strings(f["var"][f["var"].attrs["_index"]])
    targets = strings(f["obs/target_gene"])
    guide = strings(f["obs/guide_vector"])
    ids = strings(f["obs"][f["obs"].attrs["_index"]])
    bn, batch = np.unique(strings(f["obs/sequencing_batch"]), return_inverse=True)
    ctrl, _ = split_controls(targets, batch, ids)
    keep = np.isin(targets, dev) | ctrl
    allowed = np.flatnonzero(keep)
    # The loader receives only development KO and readout INT row indices.
    labels = np.array([("INT" if targets[i] == "INT" else guide[i]) for i in allowed])
    all_guides, codes = np.unique(labels, return_inverse=True)
    gids = np.full(len(ids), -1)
    gids[allowed] = batch[allowed] * len(all_guides) + codes
    n_groups = 2 * len(all_guides)
    sums = np.zeros((n_groups, len(support)))
    depth = np.zeros(n_groups)
    n = np.bincount(gids[allowed], minlength=n_groups)
    pos = pd.Index(genes).get_indexer(support)
    assert np.all(pos >= 0)
    for ix, lib, block in Counts(f["X"]).selected(allowed, pos):
        group = gids[ix]
        np.add.at(depth, group, lib)
        membership = sparse.csr_matrix(
            (np.ones(len(ix)), (group, np.arange(len(ix)))), shape=(n_groups, len(ix))
        )
        sums += (membership @ block).toarray()
    glabels = pd.DataFrame(
        {"guide": labels, "target": targets[allowed]}
    ).drop_duplicates()
    assert glabels.guide.is_unique
    meta = pd.DataFrame(
        {
            "batch": np.repeat(bn, len(all_guides)),
            "guide": np.tile(all_guides, 2),
            "cells": n,
            "depth": depth,
        }
    )
    meta["target"] = meta.guide.map(glabels.set_index("guide").target)
    return sums, meta


def contrasts(sums, meta, support, signatures, level):
    key = meta.groupby(["batch", level], sort=True).ngroup().to_numpy()
    g = (
        meta.groupby(["batch", level], sort=True)
        .agg(
            cells=("cells", "sum"),
            depth=("depth", "sum"),
            target_name=("target", "first"),
        )
        .reset_index()
    )
    total = np.zeros((len(g), len(support)))
    np.add.at(total, key, sums)
    logged = np.log1p(1e4 * total / g.depth.replace(0, np.nan).to_numpy()[:, None])
    controls = {
        b: logged[i]
        for i, b in zip(g.index[g[level] == "INT"], g.loc[g[level] == "INT", "batch"])
    }
    shift = logged - np.stack([controls[b] for b in g.batch])
    for name, sig in signatures.items():
        col = support.get_indexer(sig.index)
        assert np.all(col >= 0)
        values = shift[:, col]
        unit = -sig.to_numpy() / np.linalg.norm(sig)
        proj = values @ unit
        norm = np.linalg.norm(values, axis=1)
        g[name] = np.divide(proj, norm, out=np.full_like(proj, np.nan), where=norm > 0)
    return g.loc[g[level] != "INT"].copy()


def top(values, n=10, low=False):
    return list(values.sort_index().sort_values(ascending=low, kind="stable").index[:n])


def overlap(a, b, low=False):
    assert set(a.index) == set(b.index)
    shared = sorted(set(top(a, low=low)) & set(top(b, low=low)))
    n = len(a)
    return {
        "n": n,
        "overlap": len(shared),
        "expected": 100 / n,
        "p_upper": float(hypergeom.sf(len(shared) - 1, n, 10, 10)),
        "shared": shared,
    }


def corr(a, b):
    return float(spearmanr(a, b).statistic)


def read_strict_table(file, sheet):
    # The deposited workbook uses ISO Strict OOXML, which some Excel readers skip.
    with ZipFile(file) as z:
        shared = [
            "".join(v.itertext())
            for v in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows = ElementTree.fromstring(
            z.read(f"xl/worksheets/sheet{sheet}.xml")
        ).findall(".//{*}row")
        table = []
        for row in rows:
            values = {}
            for cell in row.findall("{*}c"):
                v = cell.findtext("{*}v")
                if v is not None:
                    col = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                    values[col] = shared[int(v)] if cell.get("t") == "s" else v
            table.append(values)
    df = pd.DataFrame(table[1:]).rename(columns=table[0])
    return df


def phenotype(file, dev):
    raw = read_strict_table(file, 1)
    assert raw.sgRNA.is_unique
    ctrl = raw.sgRNA.str.fullmatch(r"INT[0-9]+_Z")
    assert ctrl.sum() >= 10
    raw = raw.loc[ctrl | raw.gene.isin(dev)].copy()
    ctrl = ctrl.loc[raw.index]
    for label, hi, lo in [
        ("rox", "rox_top", "rox_bot"),
        ("survival", "surv_end", "surv_t0"),
    ]:
        for rep in ("r1", "r2"):
            val = np.log2(
                (raw[f"iA_{hi}_{rep}"].astype(float) + 0.5)
                / (raw[f"iA_{lo}_{rep}"].astype(float) + 0.5)
            )
            raw[f"{label}_{rep}"] = val - val[ctrl].median()
    targets = raw.loc[~ctrl].copy()
    keys = ["rox_r1", "rox_r2", "survival_r1", "survival_r2"]
    panel = targets.groupby("gene")[keys].median()
    panel["paired_negative_guides"] = (
        (targets.rox_r1.lt(0) & targets.rox_r2.lt(0)).groupby(targets.gene).sum()
    )
    panel["guide_count"] = targets.groupby("gene").size()
    assert set(panel.index) == set(dev)
    ov = overlap(panel.rox_r1, panel.rox_r2, low=True)
    panel["repeats_low10"] = panel.index.isin(ov["shared"])
    panel["functional_lead"] = (
        panel.repeats_low10
        & (panel[["rox_r1", "rox_r2"]].max(axis=1) <= -0.5)
        & (panel[["survival_r1", "survival_r2"]].min(axis=1) >= -0.5)
        & (panel.paired_negative_guides >= 2)
    )
    summary = {
        "replicate_rho": corr(panel.rox_r1, panel.rox_r2),
        "low10": ov,
        "intergenic_guides": int(ctrl.sum()),
        "functional_leads": sorted(panel.index[panel.functional_lead]),
        "survival_rho": corr(panel.survival_r1, panel.survival_r2),
    }
    return panel, summary


def load_development_split(results):
    """Validate the holdout receipt before using its development panel to select cells."""
    receipt = json.loads((results / "result.json").read_text())
    source = (results / "split.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != receipt["split_sha256"]:
        raise ValueError("Development split does not match the recorded holdout run")
    if (
        receipt["release_md5"] != RELEASE_MD5
        or receipt["signature_sha256"] != SIGNATURE_SHA
    ):
        raise ValueError("Holdout receipt uses a different release or signature")
    return json.loads(source)


def run(data, source, out):
    split = load_development_split(ROOT.parent / "results")
    for name, digest in SHA.items():
        assert file_hash(source / name) == digest
    assert file_hash(source / PHENO, "md5") == "b7996d3a4b806b701802833be47b69a7"
    assert (
        file_hash(data, "md5") == RELEASE_MD5 and file_hash(SIGNATURE) == SIGNATURE_SHA
    )
    dev = split["development"]
    pools, groups, gmeta = grubman_pools(source)
    sig2 = disease_contrast(pools, groups)
    with np.load(SIGNATURE, allow_pickle=True) as ss:
        sea = pd.Series(ss["sig_seaad_Astrocyte"], index=ss["genes"])
    with h5py.File(data, "r", rdcc_nbytes=48 << 20) as f:
        genes = set(strings(f["var"][f["var"].attrs["_index"]]))

        def select(s):
            s = s.loc[s.index.isin(genes)]
            return s.iloc[np.argsort(-np.abs(s.to_numpy()))[:2000]]

        signatures = {"sea": select(sea), "grubman": select(sig2)}
        omissions = {}
        for ad, control in itertools.product(
            groups[groups == "AD"].index, groups[groups == "ct"].index
        ):
            name = f"omit_{ad}_{control}"
            omissions[name] = (ad, control)
            signatures[name] = select(
                disease_contrast(pools, groups.drop([ad, control]))
            )
        support = signatures["sea"].index
        for signature in signatures.values():
            support = support.union(signature.index)
        sums, meta = bulk_by_guide(f, dev, support)
    pooled = contrasts(sums, meta, support, signatures, "target")
    scored = contrasts(sums, meta, support, {"sea": signatures["sea"]}, "guide")
    a, b = split["batch_order"]
    ko = pooled.pivot(index="target", columns="batch", values=["sea", "grubman"])
    original = pd.read_csv(ROOT.parent / "results/development_scores.csv").pivot(
        index="target", columns="batch", values="cosine"
    )
    np.testing.assert_allclose(
        ko.sea.loc[original.index, original.columns], original, atol=1e-10, rtol=0
    )
    assert set(scored.target_name) == set(dev) and set(ko.index) == set(dev)
    sc = overlap(ko.sea[a], ko.sea[b])
    sensitivity_rows = []
    for name, (ad, control) in omissions.items():
        scores = pooled.pivot(index="target", columns="batch", values=name).sort_index()
        ranks = scores.rank(method="first", ascending=False).astype(int)
        for target in sc["shared"]:
            sensitivity_rows.append(
                {
                    "target": target,
                    "omitted_ad_pool": ad,
                    "omitted_control_pool": control,
                    "score_1": scores.at[target, a],
                    "score_2": scores.at[target, b],
                    "rank_1": ranks.at[target, a],
                    "rank_2": ranks.at[target, b],
                }
            )
    ga = scored.pivot(
        index=["target_name", "guide"], columns="batch", values="cells"
    ).fillna(0)
    guide_rows = []
    for t, group in ga.groupby(level=0):
        min_n = group.min(axis=1).droplevel(0)
        eligible = (
            min_n[min_n >= 20].sort_index().sort_values(ascending=False, kind="stable")
        )
        if len(eligible) < 2:
            continue
        guide1, guide2 = eligible.index[:2]
        sub = scored[scored.target_name == t].set_index(["guide", "batch"])
        row = {"target": t, "guide_1": guide1, "guide_2": guide2}
        for suffix, (v, bt) in zip(
            ("1a", "1b", "2a", "2b"), itertools.product([guide1, guide2], [a, b])
        ):
            row[suffix] = sub.loc[(v, bt), "sea"]
        guide_rows.append(row)
    guides = pd.DataFrame(guide_rows).set_index("target")
    guides["four_positive"] = guides[["1a", "1b", "2a", "2b"]].min(axis=1) > 0
    ptab, ps = phenotype(source / PHENO, dev)
    detailed = ptab.copy()
    for reference in ("sea", "grubman"):
        for idx, bt in enumerate((a, b), 1):
            s = ko[reference][bt]
            detailed[f"{reference}_{idx}"] = s
            # symbol is already sorted; exact tied rankings follow freezes above
            detailed[f"{reference}_rank_{idx}"] = (
                s.sort_index().rank(method="first", ascending=False).astype(int)
            )
    detailed["four_positive"] = guides.four_positive.reindex(detailed.index).astype(
        "boolean"
    )
    detailed["cross_reference_lead"] = (
        detailed.index.isin(sc["shared"])
        & detailed.four_positive.fillna(False)
        & (detailed[["grubman_1", "grubman_2"]].min(axis=1) > 0)
        & (detailed[["grubman_rank_1", "grubman_rank_2"]].max(axis=1) <= len(dev) / 4)
    )
    rna = sorted(detailed.index[detailed.cross_reference_lead])
    merged = sea.index.intersection(sig2.index)
    result = {
        "scope": "post-gate exploratory analysis on development targets only",
        "development": len(dev),
        "reserved_responses_accessed": False,
        "SEA_shortlist": sc,
        "cross_guide": {
            "eligible": len(guides),
            "guide1_batch1_vs_guide2_batch2": corr(guides["1a"], guides["2b"]),
            "guide2_batch1_vs_guide1_batch2": corr(guides["2a"], guides["1b"]),
        },
        "independent_reference": dict(
            **gmeta,
            shared_genes=len(merged),
            signature_spearman=corr(sea[merged], sig2[merged]),
            between_study_rank_rho_by_batch=[
                corr(ko.sea[bt], ko.grubman[bt]) for bt in (a, b)
            ],
            independent_batch_repeatability=corr(ko.grubman[a], ko.grubman[b]),
            shortlist_shared_across_references=rna,
        ),
        "cellrox": dict(
            **ps,
            mean_sea_vs_mean_cellrox=corr(
                ko.sea.mean(axis=1).loc[ptab.index],
                ptab[["rox_r1", "rox_r2"]].mean(axis=1),
            ),
        ),
        "joint_leads": sorted(set(rna) & set(ps["functional_leads"])),
    }
    out.mkdir(parents=True, exist_ok=False)
    detailed.to_csv(out / "target_outcomes.csv")
    guides.to_csv(out / "guide_checks.csv")
    pd.DataFrame(sensitivity_rows).to_csv(
        out / "reference_sensitivity.csv", index=False
    )
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "source", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.data, args.source, args.out)
