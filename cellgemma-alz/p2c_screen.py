"""Describe measured target-minus-control shifts along donor-level AD signatures."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np


def bulks(path, col, symmap=None, min_cells=300, cache=None):
    if cache and cache.exists():
        with np.load(cache, allow_pickle=True) as z:
            return list(map(str, z["genes"])), {str(k): z[f"b_{k}"] for k in z["keys"]}

    import anndata as ad

    dataset = ad.read_h5ad(path, backed="r")
    try:
        labels = np.asarray(dataset.obs[col].astype(str))
        genes = list(dataset.var_names.astype(str))
        matrix = dataset.X
        counts = {}
        for target in sorted(set(labels)):
            indices = np.flatnonzero(labels == target)
            if len(indices) < min_cells:
                continue
            total = np.zeros(len(genes), dtype=np.float64)
            for start in range(0, len(indices), 4000):
                block = matrix[indices[start : start + 4000]]
                total += np.asarray(block.sum(axis=0)).ravel()
            counts[target] = total
    finally:
        dataset.file.close()

    if symmap is not None:
        mapped = [i for i, g in enumerate(genes) if g in symmap]
        symbols = [symmap[genes[i]] for i in mapped]
        genes, locations = np.unique(symbols, return_inverse=True)
        counts = {
            target: np.bincount(locations, weights=row[mapped], minlength=len(genes))
            for target, row in counts.items()
        }

    normalized = {
        target: np.log1p(row / max(row.sum(), 1) * 1e4)
        for target, row in counts.items()
    }
    if cache:
        np.savez_compressed(
            cache,
            genes=np.asarray(genes),
            keys=list(normalized),
            **{f"b_{k}": v for k, v in normalized.items()},
        )
    return genes, normalized


def screen(bulks, control, genes, signature, signature_genes, label, topk=2000):
    gene_index = {gene: i for i, gene in enumerate(genes)}
    pairs = [
        (i, gene_index[gene])
        for i, gene in enumerate(signature_genes)
        if gene in gene_index
    ]
    if not pairs:
        raise ValueError(f"{label} has no shared genes")
    sig_columns, bulk_columns = np.array(pairs).T
    common = signature[sig_columns]
    support = np.argsort(-np.abs(common))[:topk]
    reversal = -common[support]
    columns = bulk_columns[support]
    reference = bulks[control][columns]
    rows = []
    for ko, bulk in bulks.items():
        if ko in (control, "NT"):
            continue
        shift = bulk[columns] - reference
        denom = np.linalg.norm(shift) * np.linalg.norm(reversal)
        if not denom:
            raise ValueError(f"Undefined reversal cosine for {label}/{ko}")
        cosine = float(shift @ reversal / denom)
        rows.append(dict(screen=label, ko=ko, reversal_cosine=round(cosine, 4)))
    return sorted(rows, key=lambda row: -row["reversal_cosine"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).parent / "run",
        help="Directory containing the archived signature NPZ files",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Optional bulk cache directory specific to this data release",
    )
    args = parser.parse_args()
    data, run = args.data_dir, args.run_dir

    def cache(name):
        if args.cache_dir:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            return args.cache_dir / f"bulks_{name}.npz"

    with np.load(run / "p2_seaad_signatures.npz", allow_pickle=True) as seaad:
        astro = seaad["sig_seaad_Astrocyte"], seaad["genes"]
        immune = seaad["sig_seaad_Immune"], seaad["genes"]
    with np.load(run / "p2_signatures_partial.npz", allow_pickle=True) as hypo:
        micro = hypo["sig_micro_hypo"], hypo["genes_hypo"]

    genes, bulk = bulks(data / "iAstrocytes.h5ad", "target_gene", cache=cache("astro"))
    rows = screen(bulk, "INT", genes, *astro, "neuroko_astro_vs_seaad_astro")
    rows += screen(bulk, "INT", genes, *micro, "neuroko_astro_vs_hypo_micro_crosscell")
    genes, bulk = bulks(data / "iNeurons.h5ad", "perturbation", cache=cache("neuron"))
    rows += screen(
        bulk, "INT", genes, *astro, "neuroko_neuron_vs_seaad_astro_crosscontext"
    )
    with gzip.open(data / "gse289721/GSM8797509_SS001_features.tsv.gz", "rt") as f:
        symmap = {
            row[0]: row[1]
            for row in csv.reader(f, delimiter="\t")
            if len(row) >= 3 and row[2] == "Gene Expression"
        }
    genes, bulk = bulks(
        data / "gse289721_perturbseq.h5ad",
        "target",
        symmap,
        min_cells=200,
        cache=cache("gse"),
    )
    rows += screen(bulk, "Non-Targeting", genes, *micro, "gse_micro_vs_hypo_micro")
    rows += screen(bulk, "Non-Targeting", genes, *immune, "gse_micro_vs_seaad_micro")
    with (run / "p2_screen.csv").open("w", newline="") as out:
        writer = csv.DictWriter(
            out, ("screen", "ko", "reversal_cosine"), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
