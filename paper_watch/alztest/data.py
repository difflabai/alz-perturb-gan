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

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DataUnavailable(RuntimeError):
    """Raised when a find's data cannot be obtained; carries the reason."""


def seaad_region_path(region: str = "LEC") -> Path:
    return DATA_DIR / f"{region}-10X-log2.h5ad"


# SEA-AD 'Overall AD neuropathological Change' -> analysis group. The
# mapping is explicit so that a missing or unexpected value raises instead
# of joining a catch-all pool.
ADNC_GROUPS = {"Not AD": "CTRL", "Low": "CTRL", "Intermediate": "EARLY", "High": "AD"}


def adnc_group(adnc):
    """Map SEA-AD ADNC categories to CTRL / EARLY / AD.

    {Not AD, Low} -> CTRL, Intermediate -> EARLY, High -> AD. Raises
    ValueError on a missing value (for example a donor absent from
    disease.csv after the left merge) or on any other category.
    """
    import numpy as np
    import pandas as pd
    values = pd.Series(np.asarray(adnc, dtype=object))
    missing = values.isna()
    if missing.any():
        raise ValueError(f"ADNC is missing for {int(missing.sum())} rows")
    stripped = values.astype(str).str.strip()
    unknown = sorted(set(stripped) - set(ADNC_GROUPS))
    if unknown:
        raise ValueError(f"unexpected ADNC values: {unknown}")
    return stripped.map(ADNC_GROUPS).to_numpy(dtype=object)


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
