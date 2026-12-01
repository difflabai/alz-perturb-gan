"""Held-out-library benchmarks for the published microglia count matrix."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist


CONTROL = "Non-Targeting"
TARGETS = ("AGFG2", "EED", "INPP5D", "MS4A6A", "PVR", "RABEP1")


def project_fold(counts, train, n_genes, n_pcs):
    """Fit feature selection, centering, PCA and whitening on training rows."""
    norm = counts.tocsr().astype(np.float32)
    totals = np.asarray(norm.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("every cell must contain RNA counts")
    norm = norm.multiply((10000 / totals)[:, None]).tocsr()
    np.log1p(norm.data, out=norm.data)
    fit = norm[train]
    mean = np.asarray(fit.mean(axis=0)).ravel()
    var = np.asarray(fit.power(2).mean(axis=0)).ravel() - mean**2
    selected = np.argsort(-var, kind="stable")[:n_genes]
    dense = norm[:, selected].toarray()
    dense -= dense[train].mean(axis=0)
    training = dense[train]
    if n_pcs > min(training.shape[0] - 1, training.shape[1]):
        raise ValueError("too few training cells or genes for the requested PCA")
    cov = training.T @ training / len(training)
    values, vectors = eigh(cov, subset_by_index=(cov.shape[0] - n_pcs, cov.shape[0] - 1))
    if np.any(values <= 1e-8):
        raise ValueError("training data do not span the requested PCs")
    return (dense @ (vectors / np.sqrt(values))).astype(np.float64), selected


def score_fold(coords, libs, labels, held, targets, max_cells, seed):
    """Compare zero, other-target mean and matched training shifts in one library."""
    libraries = sorted(set(libs))
    training = [lib for lib in libraries if lib != held]
    groups = {}
    for lib in libraries:
        for target in (CONTROL, *targets):
            rows = coords[(libs == lib) & (labels == target)]
            if len(rows) < 2:
                raise ValueError(f"{lib}/{target} requires at least two cells")
            groups[lib, target] = rows
    shifts = np.array([
        np.mean([groups[lib, t].mean(0) - groups[lib, CONTROL].mean(0)
                 for lib in training], axis=0)
        for t in targets
    ])
    rng = np.random.default_rng(seed)

    def sample(rows):
        if len(rows) <= max_cells:
            return rows
        return rows[rng.choice(len(rows), max_cells, replace=False)]

    controls = sample(groups[held, CONTROL])
    within_controls = pdist(controls).mean()
    results = []
    for idx, target in enumerate(targets):
        actual = groups[held, target].mean(0) - groups[held, CONTROL].mean(0)
        distances = np.linalg.norm(shifts - actual, axis=1)
        closer = np.count_nonzero(distances < distances[idx])
        tied = np.count_nonzero(distances == distances[idx]) - 1
        rank = 1 + closer + tied / 2
        target_sample = sample(groups[held, target])
        within = within_controls + pdist(target_sample).mean()
        other = np.delete(shifts, idx, axis=0).mean(0)
        predictions = {"zero": np.zeros_like(actual), "other_targets": other, "matched": shifts[idx]}
        row = {"target": target, "rank": float(rank)}
        for name, shift in predictions.items():
            row[f"sq_error_{name}"] = float(np.square(actual - shift).sum())
            row[f"energy_u_{name}"] = float(2 * cdist(controls + shift, target_sample).mean() - within)
        denom = np.linalg.norm(actual) * np.linalg.norm(shifts[idx])
        row["shift_cosine"] = float(np.dot(actual, shifts[idx]) / denom) if denom else None
        results.append(row)
    metrics = [key for key in results[0] if key != "target"]
    means = {key: float(np.mean([r[key] for r in results]))
             if all(r[key] is not None for r in results) else None for key in metrics}
    return {"held_out_library": str(held), "training_libraries": list(map(str, training)),
            "n_control": len(groups[held, CONTROL]),
            "n_target": {t: len(groups[held, t]) for t in targets},
            "means_across_targets": means, "per_target": results}


def evaluate(matrix, n_genes=2000, n_pcs=30, targets=TARGETS, max_cells=256, seed=20261201,
             holdout="library"):
    libs = matrix.obs["library"].astype(str).to_numpy()
    labels = matrix.obs["target"].astype(str).to_numpy()
    selected = np.isin(labels, (CONTROL, *targets))
    libs, labels = libs[selected], labels[selected]
    counts = matrix.X[selected]
    unique = sorted(set(libs))
    if len(unique) < 2 or len(targets) < 2 or max_cells < 2:
        raise ValueError("two or more libraries, targets and evaluation cells are required")
    if holdout == "library":
        held_sets = [[lib] for lib in unique]
    elif holdout == "experiment" and set(unique) == {"SS001", "SS002", "AS001", "AS002"}:
        held_sets = [["AS001", "AS002"], ["SS001", "SS002"]]
    else:
        raise ValueError("experiment holdout requires both libraries of each published experiment")
    folds = []
    for held_libraries in held_sets:
        train = ~np.isin(libs, held_libraries)
        coords, _ = project_fold(counts, train, n_genes, n_pcs)
        for held in held_libraries:
            keep = train | (libs == held)
            folds.append(score_fold(coords[keep], libs[keep], labels[keep], held, targets, max_cells, seed))
    return {"schema": "gse289721-library-transfer/1", "holdout": holdout,
            "seed": seed, "n_selected": int(selected.sum()),
            "n_genes_selected": n_genes, "n_pcs": n_pcs, "max_cells_energy": max_cells, "folds": folds}
