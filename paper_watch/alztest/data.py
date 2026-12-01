"""Data loaders for the paper-watch tests.

Each loader either returns real data or raises DataUnavailable with a
precise, checkable reason (access terms, accession, what was tried).
Tests convert DataUnavailable into a clean pytest skip — a gated dataset
is a finding about access, never a silent pass and never a fake run.

The NeuroKO release loader and grouped evaluation live in alztest/neuroko.py.
Historical access checks for NeuroKO, panAD and GNPC are recorded in
notes/blocked_finds.md.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DataUnavailable(RuntimeError):
    """Raised when a find's data cannot be obtained; carries the reason."""


def seaad_region_path(region: str = "LEC") -> Path:
    return DATA_DIR / f"{region}-10X-log2.h5ad"


ABC_BASE = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com"


def load_seaad_obs(region: str = "LEC"):
    """SEA-AD multiregion processed snRNA (Allen Brain Cell Atlas, open).

    Source: expression_matrices/SEA-AD-Multiregion-10X/20260630/ in the
    public allen-brain-cell-atlas S3 bucket (Allen Institute Terms of
    Use, noncommercial research). Returns the backed AnnData so callers
    can subsample rows without loading the full matrix. The expression
    file's own obs carries only barcodes; annotations come from
    seaad_annotations().
    """
    p = seaad_region_path(region)
    if not p.exists():
        raise DataUnavailable(
            f"SEA-AD {region} file not downloaded to {p}. It is open at "
            f"{ABC_BASE}/expression_matrices/SEA-AD-Multiregion-10X/20260630/"
            f"{region}-10X-log2.h5ad"
        )
    import anndata as ad
    return ad.read_h5ad(p, backed="r")


def seaad_annotations(region: str = "LEC", *, include_cognition: bool = False):
    """Per-cell annotations for a SEA-AD region, as a DataFrame indexed
    by cell_label, with donor_label, subclass, and adnc columns.
    Pass include_cognition to also require the Cognitive Status field.

    Assembled from the ABC metadata release (all verified present in the
    public bucket on 2026-11-17):
      - metadata/SEA-AD-Multiregion-10X/20260801/cell_metadata.csv
        streamed and filtered to this region -> data/<region>_cells.csv
      - metadata/SEA-AD-Multiregion-taxonomy/20260711/
        cell_to_cluster_membership.csv filtered to this region's cells
        -> data/<region>_clusters.csv, joined to subclass names via
        cluster_annotation_term.csv -> data/cluster_terms.csv
      - metadata/SEA-AD-Multiregion-10X/20260801/disease.csv (donor
        pathology: 'Overall AD neuropathological Change' in
        Not AD / Low / Intermediate / High) -> data/disease.csv
    """
    import pandas as pd
    cells_p = DATA_DIR / f"{region.lower()}_cells.csv"
    clus_p = DATA_DIR / f"{region.lower()}_clusters.csv"
    terms_p = DATA_DIR / "cluster_terms.csv"
    dis_p = DATA_DIR / "disease.csv"
    missing = [str(p) for p in (cells_p, clus_p, terms_p, dis_p) if not p.exists()]
    if missing:
        raise DataUnavailable(f"SEA-AD annotation pieces missing: {missing}")
    cells = pd.read_csv(cells_p, usecols=[
        "cell_label", "cell_barcode", "barcoded_cell_sample_label", "donor_label"])
    clus = pd.read_csv(clus_p, usecols=["cell_label", "label"])
    clus = clus.rename(columns={"label": "cluster_label"})
    terms = pd.read_csv(terms_p)  # cluster_label (supertype) -> subclass
    disease_columns = ["donor_label", "Overall AD neuropathological Change"]
    if include_cognition:
        disease_columns.append("Cognitive Status")
    dis = pd.read_csv(dis_p, usecols=disease_columns)
    df = (cells.merge(clus, on="cell_label", how="inner")
               .merge(terms, on="cluster_label", how="left")
               .merge(dis, on="donor_label", how="left"))
    df = df.rename(columns={"Overall AD neuropathological Change": "adnc",
                            "Cognitive Status": "cognition"})
    return df.set_index("cell_label")


def load_psychad(path: Path | None = None):
    """Public PsychAD MSSM microglial raw counts and three diagnosis labels."""
    if path is None:
        path = Path(os.environ.get("PSYCHAD_H5AD", DATA_DIR / "psychad-mssm-microglia.h5ad"))
    if not path.is_file():
        raise DataUnavailable(
            f"PsychAD microglia export missing at {path}. Set PSYCHAD_H5AD "
            "to the public CELLxGENE extract described in notes/psychad_cross_disorder.md."
        )
    import anndata as ad
    return ad.read_h5ad(path)


PEREZ_UNTREATED_H5AD_SIZE = 31365866293


def perez_data_dir() -> Path:
    return Path(os.environ.get("PEREZ_DATA_DIR", DATA_DIR))


def perez_untreated_dir() -> Path:
    return perez_data_dir() / "perez_untreated" / "untreated_h5ad_and_metadata"


def load_perez_untreated_metadata(*, columns=None):
    """Perez-Alcantara pooled iPSC-microglia, Untreated arm — cell metadata.

    Washer & Perez-Alcantara et al., Nature Genetics 2026. Zenodo
    record 10.5281/zenodo.21471267 (v3, CC-BY 4.0): the Untreated zip
    (5,727,317,598 B, assembled byte-exact 2026-11-22) carries
    untreated.h5ad (31,365,866,293 B uncompressed) and
    untreated_metadata.csv (862,274 cells x 242 donors, demultiplexed:
    donor_id / prob_max / best_singlet). Iteration-1 sanity lives in
    tests/test_perez_genotype.py; the expression check verifies
    sparse raw counts in the original h5ad.
    """
    p = perez_untreated_dir() / "untreated_metadata.csv"
    if not p.exists():
        raise DataUnavailable(
            "Perez-Alcantara Untreated metadata not present locally. "
            "Download untreated_h5ad_and_metadata.zip from Zenodo "
            "record 10.5281/zenodo.21471267 into data/ and extract "
            "into data/perez_untreated/.")
    import pandas as pd
    if columns is not None:
        return pd.read_csv(p, usecols=columns, low_memory=False)
    return pd.read_csv(p, index_col=0, low_memory=False)


def perez_untreated_h5ad() -> Path:
    """Path to the extracted Untreated h5ad; DataUnavailable until the
    extraction is complete (partial files fail the size check)."""
    p = perez_untreated_dir() / "untreated.h5ad"
    if not p.exists() or p.stat().st_size != PEREZ_UNTREATED_H5AD_SIZE:
        have = p.stat().st_size if p.exists() else 0
        raise DataUnavailable(
            f"Perez-Alcantara Untreated h5ad extraction incomplete: "
            f"{have} of {PEREZ_UNTREATED_H5AD_SIZE} bytes present at {p}.")
    return p


def perez_bin1_genotypes() -> dict:
    """Donor -> BIN1 eQTL (2_127135234_C_T) dosage 0/1/2, extracted
    from the record VCF by scripts/perez_extract_bin1.py."""
    p = perez_data_dir() / "perez_bin1_genotypes.csv"
    if not p.exists():
        raise DataUnavailable(
            f"Perez BIN1 genotypes not extracted (expected {p}; "
            "run scripts/perez_extract_bin1.py)")
    out = {}
    with p.open() as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            name = str(row["donor_id"])
            dosage = int(row["bin1_dosage"])
            if not name or dosage not in (0, 1, 2):
                raise ValueError("Expected a donor and diploid biallelic dosage")
            keys = [name]
            if name.startswith("HPSI") and "-" in name:
                keys.append(name.split("-", 1)[1])
            for key in keys:
                if key in out:
                    raise ValueError(f"Duplicate or ambiguous donor ID: {key}")
                out[key] = dosage
    return out


def read_bin1_variant(lines):
    """Read complete diploid 2_127135234_C_T calls from VCF text rows."""
    samples = []
    for line in lines:
        if line.startswith("#CHROM"):
            samples = line.rstrip().split("\t")[9:]
        elif samples and line.startswith("2\t127135234\t"):
            fields = line.rstrip().split("\t")
            if fields[3:5] != ["C", "T"]:
                continue
            if len(fields) != len(samples) + 9 or len(samples) != len(set(samples)):
                raise ValueError("Inconsistent sample columns")
            gt_index = fields[8].split(":").index("GT")
            rows = []
            for name, field in zip(samples, fields[9:]):
                values = field.split(":")
                if len(values) <= gt_index:
                    continue
                alleles = values[gt_index].replace("|", "/").split("/")
                if "." in alleles:
                    continue
                if len(alleles) != 2 or not set(alleles) <= {"0", "1"}:
                    raise ValueError(f"Invalid diploid biallelic genotype for {name}")
                rows.append((name, alleles.count("1")))
            return rows
    raise ValueError("Missing biallelic 2_127135234_C_T record")
