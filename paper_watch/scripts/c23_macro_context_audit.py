"""Cycle 23 conversion (top find): Macro-style context-specificity
audit on this watch's own GSE289721 Perturb-seq screen.

Source: Li et al., Macro, arXiv:2612.21315v2 (2026-12-15).
Abstract read in full 2026-12-18. Headline measured results:
across 310 knockdowns in Jurkat and K562, 47,681 target-readout
gene pairs reached the effect threshold in at least one line;
86.4% reached it in only one line, 0.26% in both with opposite
signs. Perturbation effects are mostly context-specific in
reach, rarely sign-flipped.

Our exposure: the GSE289721 conversion (cycles 5-9) pooled four
libraries (SS001, SS002, AS001, AS002 = vehicle vs poly(I:C) x
two experiments, per the cycle-6/8 notes) into one fit. The
library -> treatment mapping is NOT stated in the local record,
so this audit treats the four libraries as four CONTEXTS
(treatment + experiment + guide-pool confounded, stated
plainly) and asks Macro's question on AD microglia data:

For each CRISPRi target, per-gene effect = pseudobulk
log-CPM(KD) - log-CPM(NT) computed WITHIN each library
(library-matched controls; the cycle-8 perturbation-specific
discipline). Then:
  (a) threshold analysis: gene pairs reaching the effect
      threshold in >= 1 library; fraction reaching it in
      exactly 1 of 4, and fraction reaching it in >= 2 with
      opposite signs (Macro's two headline statistics);
  (b) cross-context agreement: pairwise cosine between
      library effect vectors per target, vs the within-library
      split-half reproducibility ceiling (NT and KD cells
      split in half within a library).
Threshold: 95th percentile of |NT split-half pseudobulk
differences| pooled across libraries/genes (a noise-derived
bar, not a tuned one). No GAN fit; expression-only audit.
"""
import json
import numpy as np
import h5py
from pathlib import Path
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 0
rng = np.random.default_rng(SEED)


def dec(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def main():
    f = h5py.File(DATA / "gse289721_perturbseq.h5ad", "r")
    targets = dec(f["obs/target/categories"][:])
    libraries = dec(f["obs/library/categories"][:])
    tcode = f["obs/target/codes"][:]
    lcode = f["obs/library/codes"][:]
    n_cells = len(tcode)
    n_genes = f["X/indptr"].shape[0] - 1 and f["var/_index/values"].shape[0]
    indptr = f["X/indptr"][:]
    indices = f["X/indices"][:]
    values = f["X/data"][:].astype(np.float64)
    X = sparse.csr_matrix((values, indices, indptr), shape=(n_cells, n_genes))

    nt_idx = targets.index("Non-Targeting")
    kd_targets = [t for t in targets if t != "Non-Targeting"]

    # Pseudobulk sums per (library, target)
    sums = {}
    counts = {}
    for li, lib in enumerate(libraries):
        for ti, tgt in enumerate(targets):
            mask = (lcode == li) & (tcode == ti)
            n = int(mask.sum())
            if n == 0:
                continue
            sums[(lib, tgt)] = np.asarray(X[mask].sum(axis=0)).ravel()
            counts[(lib, tgt)] = n

    def logcpm(vec):
        tot = vec.sum()
        return np.log1p(vec / tot * 1e6) if tot > 0 else np.zeros_like(vec)

    # Noise threshold from NT split-half differences
    noise = []
    for lib in libraries:
        li = libraries.index(lib)
        cells = np.where((lcode == li) & (tcode == nt_idx))[0]
        perm = rng.permutation(cells)
        half = len(cells) // 2
        a = np.asarray(X[perm[:half]].sum(axis=0)).ravel()
        b = np.asarray(X[perm[half:2 * half]].sum(axis=0)).ravel()
        noise.append(np.abs(logcpm(a) - logcpm(b)))
    noise_mat = np.stack(noise)  # (n_libraries, n_genes)
    # restrict to genes detected in NT pseudobulk of >=1 library
    detected = np.zeros(n_genes, dtype=bool)
    for lib in libraries:
        detected |= sums[(lib, "Non-Targeting")] > 0
    thr = float(np.percentile(noise_mat[:, detected], 95))
    # split-half ceiling: KD effect from half the cells vs other half
    ceil_cos = []
    for lib in libraries:
        for tgt in kd_targets:
            li = libraries.index(lib)
            ti = targets.index(tgt)
            cells = np.where((lcode == li) & (tcode == ti))[0]
            if len(cells) < 40:
                continue
            perm = rng.permutation(cells)
            half = len(cells) // 2
            nt = logcpm(sums[(lib, "Non-Targeting")])
            ea = logcpm(np.asarray(X[perm[:half]].sum(axis=0)).ravel()) - nt
            eb = logcpm(np.asarray(X[perm[half:2 * half]].sum(axis=0)).ravel()) - nt
            d = np.linalg.norm(ea) * np.linalg.norm(eb)
            if d > 0:
                ceil_cos.append(float(ea @ eb / d))

    # Per-library effect vectors
    effects = {}  # (lib, tgt) -> vector over detected genes
    for lib in libraries:
        nt = logcpm(sums[(lib, "Non-Targeting")])
        for tgt in kd_targets:
            effects[(lib, tgt)] = logcpm(sums[(lib, tgt)]) - nt

    det_idx = np.where(detected)[0]
    total_pairs = 0
    single_ctx = 0
    opp_sign = 0
    cross_cos = []
    per_target = {}
    for tgt in kd_targets:
        vecs = np.stack([effects[(lib, tgt)][det_idx] for lib in libraries])
        hit = np.abs(vecs) > thr
        nhit = hit.sum(axis=0)
        pairs = int((nhit >= 1).sum())
        total_pairs += pairs
        single_ctx += int((nhit == 1).sum())
        # opposite signs among genes hit in >=2 libraries
        for j in np.where(nhit >= 2)[0]:
            signs = np.sign(vecs[hit[:, j], j])
            if (signs > 0).any() and (signs < 0).any():
                opp_sign += 1
        cosines = []
        for a in range(len(libraries)):
            for b in range(a + 1, len(libraries)):
                d = np.linalg.norm(vecs[a]) * np.linalg.norm(vecs[b])
                if d > 0:
                    c = float(vecs[a] @ vecs[b] / d)
                    cosines.append(c)
                    cross_cos.append(c)
        per_target[tgt] = {
            "pairs_hit_any": pairs,
            "pairs_hit_single_library": int((nhit == 1).sum()),
            "mean_cross_library_cosine": float(np.mean(cosines)) if cosines else None,
        }

    out = {
        "seed": SEED,
        "n_cells": int(n_cells),
        "n_genes_detected": int(detected.sum()),
        "libraries": libraries,
        "targets": kd_targets,
        "noise_threshold_logcpm_p95": thr,
        "total_target_gene_pairs_hit_any_library": total_pairs,
        "frac_pairs_single_library": single_ctx / total_pairs if total_pairs else None,
        "n_pairs_opposite_sign_multi_library": int(opp_sign),
        "frac_pairs_opposite_sign_of_hit": opp_sign / total_pairs if total_pairs else None,
        "mean_cross_library_cosine": float(np.mean(cross_cos)) if cross_cos else None,
        "median_cross_library_cosine": float(np.median(cross_cos)) if cross_cos else None,
        "split_half_ceiling_cosine_mean": float(np.mean(ceil_cos)) if ceil_cos else None,
        "split_half_ceiling_cosine_median": float(np.median(ceil_cos)) if ceil_cos else None,
        "per_target": per_target,
        "macro_reference": {"frac_single_context": 0.864, "frac_opposite_sign": 0.0026,
                            "note": "Jurkat/K562, 310 KDs, arXiv:2612.21315v2 abstract"},
    }
    (DATA / "c23_macro_context_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_target"}, indent=2))
    print("per-target:", json.dumps(per_target, indent=2))


if __name__ == "__main__":
    main()
