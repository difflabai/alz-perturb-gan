"""Donor-held-out covariance and centroid controls for lysosome–DAM coupling."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


LYSO = ["LAMP1", "LAMP2", "CTSD", "CTSB", "CTSS", "NPC1", "NPC2",
        "LIPA", "GBA", "PSAP", "ATP6V1H"]
DAM = ["APOE", "TREM2", "TYROBP", "LPL", "CST7", "SPP1", "ITGAX",
       "CLEC7A", "AXL", "CD9", "GPNMB"]
N_CELLS = 50
RESAMPLES = 2000


def expression(adata):
    symbols = adata.var["feature_name"].to_numpy()
    ids = adata.var["feature_id"].to_numpy()
    columns = []
    lyso, dam = [], []
    for gene in LYSO + DAM:
        # The PsychAD export identifies GBA (current symbol GBA1) by Ensembl ID.
        matches = np.flatnonzero(ids == "ENSG00000177628" if gene == "GBA" else symbols == gene)
        if gene == "CTSD" and not len(matches):
            matches = np.flatnonzero(ids == "ENSG00000117984")
            if not len(matches):  # Absent in the public MSSM export.
                continue
        if len(matches) != 1:
            raise ValueError(f"expected one {gene} marker, found {len(matches)}")
        columns.append(matches.item())
        (lyso if gene in LYSO else dam).append(gene)
    # Read sparse count blocks. Materialize the 22 retained columns only.
    blocks = []
    for start in range(0, adata.n_obs, 1024):
        counts = adata.X[start:start + 1024]
        total = np.asarray(counts.sum(axis=1), dtype=float).ravel()
        if not np.isfinite(total).all() or (total <= 0).any():
            raise ValueError("invalid cell library size")
        blocks.append(np.log1p(counts[:, columns].toarray() * (1e4 / total[:, None])))
    return np.vstack(blocks), lyso, dam


def donor_split(donors, diagnoses):
    eligible = {}
    for donor in np.unique(donors):
        rows = np.flatnonzero(donors == donor)
        labels = np.unique(diagnoses[rows])
        if len(labels) != 1:
            raise ValueError(f"inconsistent diagnosis for {donor}")
        if labels[0] in {"control", "Alzheimer"} and len(rows) >= N_CELLS:
            eligible[donor] = (labels[0], rows)
    controls = sorted(d for d, (label, _) in eligible.items() if label == "control")
    shuffled = np.random.default_rng(0).permutation(controls)
    reference = set(shuffled[:len(shuffled) // 2])
    if len(reference) < 2 or sum(label == "Alzheimer" for label, _ in eligible.values()) < 2:
        raise ValueError("insufficient eligible donors")
    return eligible, reference


def donor_scores(matrix, eligible, reference, seed, n_lyso, *, within_donor_covariance=False):
    rng = np.random.default_rng(seed)
    sample = {d: rng.choice(rows, N_CELLS, replace=False) for d, (_, rows) in eligible.items()}
    train = np.concatenate([sample[d] for d in sorted(reference)])
    spread = matrix[train].std(0)
    if not np.isfinite(spread).all() or (spread <= 0).any():
        raise ValueError("program marker has undefined scale on reference donors")
    z = (matrix - matrix[train].mean(0)) / spread
    programs = np.column_stack([z[:, :n_lyso].mean(1), z[:, n_lyso:].mean(1)])
    center = programs[train].mean(0)
    if within_donor_covariance:
        cov = np.mean([np.cov(programs[sample[d]].T) for d in sorted(reference)], axis=0)
    else:
        cov = np.cov(programs[train].T)
    scores = {"control": [], "Alzheimer": []}
    for d in sorted(sample.keys() - reference):
        first, second = np.split(programs[sample[d]], 2)
        if np.any(second.std(0) == 0):
            raise ValueError(f"undefined coupling for donor {d}")
        scores[eligible[d][0]].append([
            np.linalg.norm(first.mean(0) - center),
            np.linalg.norm(np.cov(first.T) - cov),
            np.corrcoef(second.T)[0, 1],
        ])
    return {label: np.asarray(rows) for label, rows in scores.items()}


def correlations(rows):
    """Last axis holds centroid, covariance and coupling. Rank donors independently."""
    ranks = rankdata(rows, axis=-2)
    ranks -= ranks.mean(axis=-2, keepdims=True)
    unit = ranks / np.linalg.norm(ranks, axis=-2, keepdims=True)
    return (unit[..., :2] * unit[..., 2:]).sum(axis=-2)


def summarize(scores, seed):
    rng = np.random.default_rng(seed + 7000)
    result = {}
    means = {}
    for label, rows in scores.items():
        rhos = correlations(rows)
        indices = rng.integers(len(rows), size=(RESAMPLES, len(rows)))
        boot = correlations(rows[indices])
        means[label] = rows[indices, 2].mean(axis=1)
        result[label] = {
            "donors": len(rows), "centroid_rho": rhos[0], "covariance_rho": rhos[1],
            "rho_difference": rhos[1] - rhos[0],
            "rho_difference_ci95": np.quantile(boot[:, 1] - boot[:, 0], [.025, .975]).tolist(),
        }
    ad, ctrl = scores["Alzheimer"][:, 2], scores["control"][:, 2]
    delta = ad.mean() - ctrl.mean()
    coupling = np.concatenate((ad, ctrl))
    hits = 0
    for _ in range(RESAMPLES):
        shuffled = rng.permutation(coupling)
        perm_delta = shuffled[:len(ad)].mean() - shuffled[len(ad):].mean()
        hits += abs(perm_delta) >= abs(delta)
    result.update(seed=seed, coupling_difference=delta,
                  coupling_difference_ci95=np.quantile(means["Alzheimer"] - means["control"],
                                                       [.025, .975]).tolist(),
                  permutation_p_two_sided=float((hits + 1) / (RESAMPLES + 1)))
    return result


def main():
    import anndata as ad

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h5ad", type=Path)
    args = cli.parse_args()
    with args.h5ad.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        matrix, lyso, dam = expression(adata)
        eligible, reference = donor_split(adata.obs["donor_id"].to_numpy(),
                                          adata.obs["diagnosis"].to_numpy())
    finally:
        adata.file.close()
    sensitivities = []
    for seed in range(3):
        within = donor_scores(matrix, eligible, reference, seed, len(lyso),
                              within_donor_covariance=True)
        summary = summarize(within, seed)
        sensitivities.append({"seed": seed, "control": summary["control"],
                              "Alzheimer": summary["Alzheimer"]})
    print(json.dumps({
        "design": "lysodam-psychad/1", "source_sha256": sha,
        "lyso_genes": lyso, "dam_genes": dam, "fit_controls": len(reference),
        "cells_per_donor": N_CELLS, "resamples": RESAMPLES,
        "within_donor_covariance_sensitivity": sensitivities,
        "results": [summarize(donor_scores(matrix, eligible, reference, seed, len(lyso)), seed)
                    for seed in range(3)],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
