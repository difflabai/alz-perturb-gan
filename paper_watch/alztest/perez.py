"""Donor-held-out, untreated Perez BIN1 expression benchmark."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .data import load_perez_untreated_metadata, perez_bin1_genotypes, perez_untreated_h5ad
from .neuroko import normalize_counts

# All phenotypes tested at this exact variant in the released untreated nominal table.
CIS = (("ENSG00000136717", "BIN1"), ("ENSG00000163161", "ERCC3"),
       ("ENSG00000169967", "MAP3K2"))
N_COMP = 30


def _read_csr_rows(path, rows):
    """Preallocated CSR row-subset straight from the h5ad arrays
    (pattern from tests/test_neuroko_perturbation.py, cycle 12)."""
    import h5py
    with h5py.File(path, "r") as f:
        X = f["X"]
        if X.attrs.get("encoding-type") not in (b"csr_matrix", "csr_matrix"):
            raise ValueError("Expected a CSR count matrix")
        indptr = X["indptr"][:]
        shape = tuple(int(v) for v in X.attrs["shape"])
        total = int(sum(int(indptr[r + 1]) - int(indptr[r]) for r in rows))
        data = np.empty(total, dtype=np.float32)
        idx = np.empty(total, dtype=np.int32)
        new_indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        cur = 0
        for i, r in enumerate(rows):
            s, e = int(indptr[r]), int(indptr[r + 1])
            if e > s:
                data[cur:cur + (e - s)] = X["data"][s:e]
                idx[cur:cur + (e - s)] = X["indices"][s:e]
                cur += e - s
            new_indptr[i + 1] = cur
    return sparse.csr_matrix((data, idx, new_indptr),
                             shape=(len(rows), shape[1]))


def _donor_ids(path):
    import h5py
    with h5py.File(path, "r") as f:
        g = f["obs"]["donor_id"]
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c)
                         for c in g["categories"][:]])
        codes = g["codes"][:]
    if np.any(codes < 0):
        raise ValueError("Missing donor ID in the h5ad")
    return cats[codes]


def split_donors(counts, geno, seed):
    """Stratify the 80/20 donor split by dosage using metadata counts only."""
    donors = [d for d in counts.index[counts >= 200] if d in geno]
    if len(donors) < 60:
        raise ValueError(f"Only {len(donors)} genotyped donors with 200 cells")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for dosage in (0, 1, 2):
        group = [d for d in donors if geno[d] == dosage]
        if len(group) < 2:
            raise ValueError(f"Dosage {dosage} needs training and test donors")
        rng.shuffle(group)
        k = max(1, round(0.2 * len(group)))
        test.extend(group[:k])
        train.extend(group[k:])
    return train, test, rng


def permute_dosages(donors, geno, rng):
    """Assign one shuffled genotype to all cells from the same training donor."""
    unique, inverse = np.unique(donors, return_inverse=True)
    return rng.permutation([geno[d] for d in unique])[inverse]


def prepare_genome(path, train_rows, test_rows, seed):
    from .harness import pca_fit_transform

    def load(rows):
        return normalize_counts(_read_csr_rows(path, rows))
    Xtr = load(train_rows)
    Xte = load(test_rows)
    n = Xtr.shape[0]
    s1 = np.asarray(Xtr.sum(0)).ravel()
    s2 = np.asarray(Xtr.multiply(Xtr).sum(0)).ravel()
    var = s2 / n - (s1 / n) ** 2
    top = np.argsort(var)[::-1][:2000]
    Ptr, proj = pca_fit_transform(
        np.asarray(Xtr[:, top].todense(), dtype=np.float64),
        n_comp=N_COMP, seed=seed)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-9
    Ptr = (Ptr - mu) / sd
    Pte = ((np.asarray(Xte[:, top].todense(), dtype=np.float64)
            - proj[0]) @ proj[1].T - mu) / sd
    return Ptr, Pte


def read_cis(path):
    """Stream the three columns after normalizing each complete count row."""
    import h5py

    with h5py.File(path) as f:
        var = f["var"]
        names = var[var.attrs["_index"]].asstr()[:]
        columns = []
        for gene_id, symbol in CIS:
            idx = np.flatnonzero((names == gene_id) | (names == symbol))
            if len(idx) != 1:
                raise ValueError(f"Expected one {symbol} ({gene_id}) in var index, found {len(idx)}")
            columns.append(int(idx[0]))
        x = f["X"]
        if x.attrs["encoding-type"] not in ("csr_matrix", b"csr_matrix"):
            raise ValueError("Expected CSR count data")
        indptr = x["indptr"][:]
        n_rows, n_cols = x.attrs["shape"]
        result = np.empty((n_rows, len(columns)), dtype=np.float32)
        for start in range(0, n_rows, 2048):
            end = min(start + 2048, n_rows)
            ptr = indptr[start:end + 1]
            sl = slice(ptr[0], ptr[-1])
            counts = sparse.csr_matrix((x["data"][sl], x["indices"][sl], ptr - ptr[0]),
                                       shape=(end - start, n_cols))
            result[start:end] = normalize_counts(counts)[:, columns].toarray()
    return result


def prepare(seed, *, cis=None):
    path = perez_untreated_h5ad()
    donors = _donor_ids(path)
    meta = load_perez_untreated_metadata(columns=["donor_id"])
    counts = meta["donor_id"].astype(str).value_counts()
    geno = perez_bin1_genotypes()
    train, test, rng = split_donors(counts, geno, seed)
    def pick(group):
        rows = []
        for donor in sorted(group):
            ids = np.flatnonzero(donors == donor)
            if len(ids) != counts[donor]:
                raise ValueError(f"Expression and metadata donor counts differ for {donor}")
            if len(ids) > 300:
                ids = rng.choice(ids, 300, replace=False)
            rows.append(ids)
        return np.sort(np.concatenate(rows))
    tr, te = pick(train), pick(test)
    if cis is None:
        xtr, xte = prepare_genome(path, tr, te, seed)
    else:
        mean, scale = cis[tr].mean(axis=0, dtype=np.float64), cis[tr].std(axis=0, dtype=np.float64)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("Cis expression must vary on training donors")
        xtr, xte = (cis[tr] - mean) / scale, (cis[te] - mean) / scale
    ctr = np.array([geno[d] for d in donors[tr]])
    cte = np.array([geno[d] for d in donors[te]])
    shuffled = permute_dosages(donors[tr], geno, np.random.default_rng(seed))
    return xtr, ctr, xte, cte, shuffled, donors[te]


def run_once(seed=0, steps=300, *, cis=None):
    from .harness import ConditionalPGAN, energy_distance as energy_distance_v, mean_shift_prediction, shift_cosine

    xtr, ctr, xte, cte, shuffled, test_donors = prepare(seed, cis=cis)
    import torch

    def fit(labels):
        # The recipe constructs its prior using the default CPU RNG before the trainer is seeded.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            gan = ConditionalPGAN(xtr.shape[1], 3, seed=seed)
            gan.fit(xtr, labels, steps=steps)
        return gan
    model = fit(ctr)
    sham = fit(shuffled)

    base = xtr[ctr == 0]
    real0 = xte[cte == 0]
    arms = {name: [] for name in ("model", "shuffled", "meanshift", "controlonly", "empirical")}
    donor_differences = []
    for dosage in (1, 2):
        real = xte[cte == dosage]
        if min(len(real), len(real0)) < 40:
            raise ValueError("Insufficient held-out cells in a dosage group")
        for name, gan in (("model", model), ("shuffled", sham)):
            pred = gan.sample(dosage, len(real), seed=seed)
            ref = gan.sample(0, len(real0), seed=seed)
            arms[name].append((energy_distance_v(pred, real, seed=seed),
                               shift_cosine(pred, ref, real, real0)))
        target = xtr[ctr == dosage]
        matched = target[np.random.default_rng(seed + dosage).integers(len(target), size=len(real))]
        arms["empirical"].append((energy_distance_v(matched, real, seed=seed),
                                  shift_cosine(target, base, real, real0)))
        # Compare both references on identical sampled control cells.
        take = np.random.default_rng(seed + dosage).integers(len(base), size=len(real))
        shifted = mean_shift_prediction(base, xtr[ctr == dosage])
        for name, pred in (("meanshift", shifted), ("controlonly", base)):
            arms[name].append((energy_distance_v(pred[take], real, seed=seed),
                               shift_cosine(pred, base, real, real0)))
        # A shared predictive draw for each arm keeps the donor bootstrap conditional on this fit.
        reference_rng = np.random.default_rng(seed + dosage)
        same_dosage = target[reference_rng.integers(len(target), size=512)]
        model_draw = model.sample(dosage, 512, seed=seed)
        donors_in_group = test_donors[cte == dosage]
        diffs = []
        for donor in np.unique(donors_in_group):
            observed = real[donors_in_group == donor]
            diffs.append(energy_distance_v(model_draw, observed, seed=seed)
                         - energy_distance_v(same_dosage, observed, seed=seed))
        donor_differences.append(np.asarray(diffs))
    out = {"seed": seed, "steps": steps, "train_cells": len(xtr), "test_cells": len(xte)}
    for name, metrics in arms.items():
        out[f"ed_{name}"], out[f"cos_{name}"] = np.mean(metrics, axis=0).tolist()
    out["by_dosage"] = {g: {name: {"ed_v": scores[g - 1][0], "shift_cosine": scores[g - 1][1]}
                              for name, scores in arms.items()} for g in (1, 2)}
    out["donor_matched_empirical_comparison"] = bootstrap_donor_gap(donor_differences, seed)
    return out


def bootstrap_donor_gap(differences, seed):
    """Equal-weight the two nonreference dosages, then resample donors within each."""
    rng = np.random.default_rng(seed)
    replicates = np.mean([rng.choice(group, (5000, len(group))).mean(axis=1)
                          for group in differences], axis=0)
    return {"model_minus_empirical_ed": float(np.mean([np.mean(g) for g in differences])),
            "held_out_donors_by_dosage_1_2": [len(g) for g in differences],
            "paired_donor_bootstrap_ci95": np.quantile(replicates, [0.025, 0.975]).tolist()}


def passes_gate(row):
    return row["cos_model"] > 0.3 and all(row["ed_model"] < row[f"ed_{arm}"]
                                          for arm in ("shuffled", "meanshift", "controlonly"))
