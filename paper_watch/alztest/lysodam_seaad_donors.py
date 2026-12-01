"""Held-out donor comparison in the original SEA-AD Immune population."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import data
from .lysodam import DAM, LYSO, UndefinedMarkerScale, correlations, eligible_donors, scores_by_donor, summarize


REGIONS = ("AnG", "LEC")
CELLS = 25
ADNC = {"High": "Alzheimer", "Not AD": "control", "Low": "control", "Intermediate": "excluded"}
PATHOLOGY_LABEL = {"Alzheimer": "High", "control": "Not AD/Low"}


def load_region(region):
    adata = data.load_seaad_obs(region)
    try:
        ann = data.seaad_annotations(region)
        keys = adata.obs["cell_barcode"].astype(str) + "-" + adata.obs["barcoded_cell_sample_label"].astype(str)
        if not keys.is_unique or not ann.index.is_unique:
            raise ValueError(f"duplicate {region} cell label")
        # Keep matrix ordering for backed sparse row reads.
        metadata = ann.reindex(keys)
        mask = metadata["subclass"] == "Immune"
        immune = metadata.loc[mask]
        labels = immune["adnc"].map(ADNC)
        if labels.isna().any() or immune["donor_label"].isna().any():
            raise ValueError(f"unrecognized or missing {region} donor metadata")
        symbols = adata.var["gene_symbol"].to_numpy()
        found = {}
        for gene in LYSO + DAM:
            indices = np.flatnonzero(np.isin(symbols, ["GBA", "GBA1"]) if gene == "GBA" else symbols == gene)
            if len(indices) > 1:
                raise ValueError(f"ambiguous {gene} column")
            if len(indices):
                found[gene] = int(indices[0])
        rows = np.flatnonzero(mask.to_numpy())
        sparse = adata[rows].X
        subset = sparse[:, list(found.values())]
        matrix = subset.toarray() if hasattr(subset, "toarray") else np.asarray(subset)
        if not np.isfinite(matrix).all():
            raise ValueError(f"non-finite {region} expression")
        return (matrix, list(found),
                eligible_donors(immune["donor_label"].astype(str).to_numpy(), labels.to_numpy(), CELLS))
    finally:
        adata.file.close()


def equal_donor_scale(matrix, eligible, fit):
    cells = [matrix[eligible[d][1]].astype(np.float64) for d in sorted(fit)]
    mu = np.mean([x.mean(0) for x in cells], axis=0)
    spread = np.sqrt(np.mean([np.mean((x - mu) ** 2, axis=0) for x in cells], axis=0))
    return mu, spread


def pooled_donors(regions, genes, *, full_reference_scale=False):
    diagnoses = {}
    for _, _, eligible in regions.values():
        for donor, (label, _) in eligible.items():
            if donor in diagnoses and diagnoses[donor] != label:
                raise ValueError(f"donor diagnosis differs by region for {donor}")
            diagnoses[donor] = label
    controls = sorted(d for d, label in diagnoses.items() if label == "control")
    reference = set(np.random.default_rng(0).permutation(controls)[:len(controls) // 2])
    results = []
    for seed in range(3):
        observations = {}
        counts = {}
        undefined = {}
        for region, (matrix, markers, eligible) in regions.items():
            fit = set(eligible) & reference
            if len(fit) < 3:
                raise ValueError(f"{region} has fewer than three fit controls")
            shared = matrix[:, [markers.index(g) for g in genes]]
            active = genes
            scale = None
            counts[region] = {"fit_controls": len(fit)}
            if full_reference_scale:
                mu, sd = equal_donor_scale(shared, eligible, fit)
                keep = sd > 0
                active = [g for g, present in zip(genes, keep) if present]
                counts[region]["absent_in_reference"] = [g for g in genes if g not in active]
                if len(active) < 16 or "GPNMB" not in active:
                    raise ValueError(f"insufficient reference marker coverage in {region}")
                scale = (mu[keep], sd[keep])
                shared = shared[:, keep]
            try:
                scores = scores_by_donor(shared, eligible, fit, seed, sum(g in LYSO for g in active),
                                         cells=CELLS, within_donor_covariance=True, gene_scale=scale)
            except UndefinedMarkerScale as exc:
                undefined[region] = [active[i] for i in exc.columns]
                continue
            for label in ("control", "Alzheimer"):
                values = [v for d, v in scores.items() if diagnoses[d] == label]
                if len(values) < 3:
                    raise ValueError(f"{region} has fewer than three evaluation donors in {label}")
                rhos = correlations(np.array(values))
                counts[region][PATHOLOGY_LABEL[label]] = {
                    "donors": len(values), "centroid_rho": rhos[0], "covariance_rho": rhos[1],
                }
            for d, row in scores.items():
                observations.setdefault(d, []).append(row)
        if undefined:
            results.append({"seed": seed, "status": "undefined reference scale",
                            "markers_by_region": undefined})
            continue
        pooled = {label: np.array([np.mean(rows, axis=0) for d, rows in sorted(observations.items())
                                  if diagnoses[d] == label]) for label in ("control", "Alzheimer")}
        result = summarize(pooled, seed)
        for label, pathology in PATHOLOGY_LABEL.items():
            result[pathology] = result.pop(label)
        result["fit_control_donors"] = len(reference)
        result["donors_scored_in_both_regions"] = sum(len(rows) == 2 for rows in observations.values())
        result["regions"] = counts
        results.append(result)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data_dir", type=Path)
    args = cli.parse_args()
    data.DATA_DIR = args.data_dir.resolve()
    regions = {region: load_region(region) for region in REGIONS}
    genes = [g for g in LYSO + DAM if all(g in markers for _, markers, _ in regions.values())]
    if len(genes) < 16 or "GPNMB" not in genes:
        raise ValueError(f"inadequate shared program coverage: {genes}")
    inputs = ["cluster_terms.csv", "disease.csv"]
    for r in REGIONS:
        inputs.extend([f"{r}-10X-log2.h5ad", f"{r.lower()}_cells.csv", f"{r.lower()}_clusters.csv"])
    hashes = {}
    for path in inputs:
        with (data.DATA_DIR / path).open("rb") as f:
            hashes[path] = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps({"design": "lysodam-seaad-donors/1", "source_sha256": hashes,
                      "lyso_genes": [g for g in genes if g in LYSO],
                      "dam_genes": [g for g in genes if g in DAM],
                      "cells_per_donor_region": CELLS, "coupling_difference": "High minus Not AD/Low",
                      "results": pooled_donors(regions, genes),
                      "full_reference_scale_sensitivity": pooled_donors(regions, genes, full_reference_scale=True)},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
