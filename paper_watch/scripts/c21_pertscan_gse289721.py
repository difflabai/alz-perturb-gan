"""Cycle 21 conversion — pertscan-style per-target gene-space detection
on local GSE289721 Perturb-seq (Hugi et al., bioRxiv 2026-12-09,
doi 10.64898/2026.12.09.772780), applied as an EVALUATION readout.

Question: on our own closed-loop screen (cycles 5-9: shared 30-PC
space; effects real and large by mean-shift, generator not proven),
does scoring each perturbation in its OWN most-discriminative gene
space detect effects more strongly than the shared space, under a
permutation null?

Design (split-half, stricter than pertscan on selection):
- Cells stratified by (target, library), split A/B (seed 0).
- Half A: regularized Welch d_j per target vs Non-Targeting (NT);
  top m=50 |d| genes = the target's gene space.
- Half B: Delta = L2 distance between target and NT mean vectors
  in (a) the target's 50-gene space, (b) the shared all-gene space.
- Null: 200 label permutations within half B (gene space fixed
  from half A — pertscan re-selects genes per permutation; the
  split-half design makes selection independent of the test half
  instead; deviation logged in the notes).
- Negative control: NT-split pseudo-target (NT vs NT) run through
  the identical pipeline; it must stay null in both spaces.
Expression: raw counts -> per-cell scale to 1e4 -> log1p, streamed
in row blocks via h5py (no densification of the full matrix).
"""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
H5 = ROOT / "data" / "gse289721_perturbseq.h5ad"
M = 50
NPERM = 200
SEED = 0
rng = np.random.default_rng(SEED)

f = h5py.File(H5, "r")
obs = f["obs"]
cats = [c.decode() for c in obs["target"]["categories"][:]]
tcodes = obs["target"]["codes"][:].astype(np.int64)
lcats = [c.decode() for c in obs["library"]["categories"][:]]
lcodes = obs["library"]["codes"][:].astype(np.int64)
targets = [c for c in cats if c != "Non-Targeting"]
NT = cats.index("Non-Targeting")
n_cells, n_genes = f["X"].attrs["shape"]
indptr = f["X"]["indptr"][:].astype(np.int64)

# stratified A/B split per (target, library)
half = np.zeros(n_cells, dtype=np.int8)  # 0=A, 1=B
for t in range(len(cats)):
    for l in range(len(lcats)):
        ii = np.where((tcodes == t) & (lcodes == l))[0]
        rng.shuffle(ii)
        half[ii[: len(ii) // 2]] = 0
        half[ii[len(ii) // 2:]] = 1

def stream_rows(rows_wanted):
    """Yield (row_idx_array, csr_block) for blocks of wanted rows."""
    rows_wanted = np.sort(rows_wanted)
    B = 1000
    for s in range(0, len(rows_wanted), B):
        blk = rows_wanted[s:s + B]
        starts, ends = indptr[blk], indptr[blk + 1]
        data = np.concatenate([f["X"]["data"][a:b] for a, b in zip(starts, ends)]).astype(np.float32)
        idx = np.concatenate([f["X"]["indices"][a:b] for a, b in zip(starts, ends)]).astype(np.int32)
        ip = np.zeros(len(blk) + 1, dtype=np.int64)
        ip[1:] = np.cumsum(ends - starts)
        yield blk, sparse.csr_matrix((data, idx, ip), shape=(len(blk), n_genes))

def lognorm(X):
    rs = np.asarray(X.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    return (sparse.diags(1e4 / rs) @ X).tocsr().log1p()

# Pass 1: per (target, half) sums / sumsq on log-normalized values
groups = {}
for t in range(len(cats)):
    for h in (0, 1):
        rows = np.where((tcodes == t) & (half == h))[0]
        s = np.zeros(n_genes); ss = np.zeros(n_genes)
        for _, Xb in stream_rows(rows):
            Xn = lognorm(Xb)
            s += np.asarray(Xn.sum(axis=0)).ravel()
            ss += np.asarray(Xn.multiply(Xn).sum(axis=0)).ravel()
        groups[(t, h)] = (s, ss, len(rows))
        print(f"pass1 {cats[t]} half{h}: n={len(rows)}", flush=True)

def welch_top(t, h=0):
    s1, ss1, n1 = groups[(t, h)]
    s0, ss0, n0 = groups[(NT, h)]
    m1, m0 = s1 / n1, s0 / n0
    v1 = np.maximum(ss1 / n1 - m1 ** 2, 0) * n1 / max(n1 - 1, 1)
    v0 = np.maximum(ss0 / n0 - m0 ** 2, 0) * n0 / max(n0 - 1, 1)
    se = np.sqrt(v1 / n1 + v0 / n0)
    eps = np.median(se[se > 0])
    d = (m1 - m0) / (se + eps)
    return np.argsort(-np.abs(d))[:M], d

# Pass 2: collect half-B rows (target + NT) once as CSR
rowsB = {}
for t in range(len(cats)):
    rows = np.where((tcodes == t) & (half == 1))[0]
    parts = [Xb for _, Xb in stream_rows(rows)]
    rowsB[t] = lognorm(sparse.vstack(parts).tocsr()) if parts else None
    print(f"pass2 {cats[t]}: {rowsB[t].shape}", flush=True)

def delta_z(Xt, X0, cols=None):
    Xt2 = Xt[:, cols] if cols is not None else Xt
    X02 = X0[:, cols] if cols is not None else X0
    mt = np.asarray(Xt2.mean(axis=0)).ravel()
    m0 = np.asarray(X02.mean(axis=0)).ravel()
    delta = float(np.linalg.norm(mt - m0))
    pooled = sparse.vstack([Xt2, X02]).tocsr()
    nt = Xt2.shape[0]
    nulls = np.empty(NPERM)
    for p in range(NPERM):
        perm = rng.permutation(pooled.shape[0])
        a = np.asarray(pooled[perm[:nt]].mean(axis=0)).ravel()
        b = np.asarray(pooled[perm[nt:]].mean(axis=0)).ravel()
        nulls[p] = np.linalg.norm(a - b)
    z = (delta - nulls.mean()) / max(nulls.std(), 1e-12)
    p_emp = float((1 + np.sum(nulls >= delta)) / (NPERM + 1))
    return delta, float(z), p_emp

results = {}
for name in targets + ["NT-split"]:
    if name == "NT-split":
        # pseudo-target: random half of NT cells in both halves
        idxA = np.where((tcodes == NT) & (half == 0))[0]
        idxB = np.where((tcodes == NT) & (half == 1))[0]
        rng.shuffle(idxA); rng.shuffle(idxB)
        # gene selection: pseudo vs rest of NT half A, via temp groups
        s_all, ss_all, n_all = groups[(NT, 0)]
        # build pseudo half-A sums by streaming the subset
        def sums_for(rows):
            s = np.zeros(n_genes); ss = np.zeros(n_genes)
            for _, Xb in stream_rows(rows):
                Xn = lognorm(Xb)
                s += np.asarray(Xn.sum(axis=0)).ravel()
                ss += np.asarray(Xn.multiply(Xn).sum(axis=0)).ravel()
            return s, ss, len(rows)
        sp, ssp, np_ = sums_for(idxA[: len(idxA) // 2])
        sr, ssr, nr = s_all - sp, ss_all - ssp, n_all - np_
        m1, m0 = sp / np_, sr / nr
        v1 = np.maximum(ssp / np_ - m1 ** 2, 0) * np_ / max(np_ - 1, 1)
        v0 = np.maximum(ssr / nr - m0 ** 2, 0) * nr / max(nr - 1, 1)
        se = np.sqrt(v1 / np_ + v0 / nr)
        d = (m1 - m0) / (se + np.median(se[se > 0]))
        cols = np.argsort(-np.abs(d))[:M]
        XB = rowsB[NT]
        # random split — row order in the object is library-grouped,
        # a row-order split is a library split (cycle-8 plate lesson)
        permB = rng.permutation(XB.shape[0])
        half_n = XB.shape[0] // 2
        Xt, X0 = XB[permB[:half_n]], XB[permB[half_n:]]
        dp, zp, pp = delta_z(Xt, X0, cols)
        ds, zs, ps = delta_z(Xt, X0, None)
        results[name] = {"per_target": {"delta": dp, "z": zp, "p": pp},
                         "shared": {"delta": ds, "z": zs, "p": ps}}
        print(name, results[name], flush=True)
        continue
    t = cats.index(name)
    cols, _ = welch_top(t)
    dp, zp, pp = delta_z(rowsB[t], rowsB[NT], cols)
    ds, zs, ps = delta_z(rowsB[t], rowsB[NT], None)
    results[name] = {"per_target": {"delta": dp, "z": zp, "p": pp},
                     "shared": {"delta": ds, "z": zs, "p": ps}}
    print(name, results[name], flush=True)

out = {"design": {"m_genes": M, "n_perm": NPERM, "seed": SEED,
                  "split": "stratified (target x library) halves; selection on A, test on B"},
       "results": results}
(ROOT / "notes" / "c21_pertscan_results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
