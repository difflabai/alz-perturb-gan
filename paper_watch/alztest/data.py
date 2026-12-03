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
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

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


def publish_h5ad(matrix, path: Path):
    """Readers take an existing H5AD as complete. Only rename a finished write."""
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}-") as staging:
        staged = Path(staging) / path.name
        matrix.write_h5ad(staged)
        staged.replace(path)


@contextmanager
def psychad_publication_lock(directory: Path, *, shared: bool):
    """Lock the containing directory so standalone read-only inputs need no sidecar."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def load_psychad(path: Path | None = None):
    """Public PsychAD MSSM microglial raw counts and three diagnosis labels."""
    matrix, _ = load_psychad_with_digest(path)
    return matrix


def load_psychad_with_digest(path: Path | None = None):
    """Read one file snapshot and verify its fetch receipt when present.

    A legacy or manually supplied H5AD can stand alone. A pending receipt,
    written by fetch before publishing a replacement, marks an incomplete
    pair even if the H5AD already exists.
    """
    if path is None:
        path = Path(os.environ.get("PSYCHAD_H5AD", DATA_DIR / "psychad-mssm-microglia.h5ad"))
    receipt = path.with_suffix(".receipt.json")
    if not path.parent.is_dir():
        raise DataUnavailable(f"PsychAD microglia export directory missing at {path.parent}")
    with psychad_publication_lock(path.parent, shared=True):
        if receipt.with_suffix(".pending").exists():
            raise ValueError(f"incomplete PsychAD publication at {path}; rerun fetch_psychad")
        if not path.is_file():
            raise DataUnavailable(
                f"PsychAD microglia export missing at {path}. Set PSYCHAD_H5AD "
                "to the public CELLxGENE extract described in notes/psychad_cross_disorder.md."
            )
        import anndata as ad
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            if receipt.exists() and json.loads(receipt.read_text()).get("sha256") != digest:
                raise ValueError(f"PsychAD SHA-256 differs from {receipt}")
            source.seek(0)
            return ad.read_h5ad(source), digest


def hypoad_microglia_path() -> Path:
    env = os.environ.get("HYPOAD_H5AD")
    if env:
        return Path(env)
    return DATA_DIR / "hypoad_microglia.h5ad"


def load_hypoad_microglia():
    """HypoAD hypothalamic microglia (Yu et al., Nature 2026).

    Source: GEO GSE342635 (public), processed series object
    GSE342635_HypoAD.h5ad — 51,107,823,722 bytes for 614,403 nuclei,
    with NO per-sample supplementary files and no per-cell-type
    subset except a neuron-only object (9.3 GB). The microglia
    compartment (~52k nuclei; 7 mostly early-stage AD + 7 age-matched
    controls among the post-mortem donors, with the familial donor AD_44
    excluded downstream by alztest.hypoad.EXCLUDE_DONORS) is produced by
    downloading the object (scripts/parallel_download.py) and running
    scripts/extract_hypoad_microglia.py, which writes
    data/hypoad_microglia.h5ad with raw counts and obs columns donor,
    condition and cell_type. Or set HYPOAD_H5AD.
    """
    p = hypoad_microglia_path()
    if Path(f"{p}.plan").exists():
        raise ValueError(f"{p} has an unfinished download plan")
    if not p.exists():
        raise DataUnavailable(
            f"HypoAD microglia extract not present at {p}. GEO GSE342635 "
            "is open but ships one 51 GB object with no per-sample files; "
            "download GSE342635_HypoAD.h5ad with scripts/parallel_download.py, "
            "run scripts/extract_hypoad_microglia.py, or set HYPOAD_H5AD."
        )
    import anndata as ad
    return ad.read_h5ad(p)

def load_gse289721():
    """GSE289721 Perturb-seq (Cardona et al., J Neuroinflammation 2025).

    CRISPRi of AD GWAS genes in human iPSC-derived microglia; the
    Perturb-seq arm covers 6 targets (AGFG2, EED, INPP5D, MS4A6A,
    PVR, RABEP1) + non-targeting control, 72 guide-capture features
    in the same matrices as the 36,601 genes. Public on GEO since
    2025-12-31 (GSE289721_RAW.tar, 4 libraries SS001/SS002/AS001/
    AS002). Guide assignment: dominant guide >= 50% of a cell's
    guide UMIs with >= 3 guide UMIs total; guide -> target via
    GSE289721_feature_ref4.csv.gz. Built object cached at
    data/gse289721_perturbseq.h5ad.
    """
    cache = DATA_DIR / "gse289721_perturbseq.h5ad"
    raw_dir = DATA_DIR / "gse289721"
    ref_p = DATA_DIR / "GSE289721_feature_ref4.csv.gz"
    if not ref_p.exists():
        ref_p = DATA_DIR / "feature_ref4.csv.gz"
    if not cache.exists() and (not raw_dir.exists() or not ref_p.exists()):
        raise DataUnavailable(
            "GSE289721 raw files not present. Download GSE289721_RAW.tar "
            "and GSE289721_feature_ref4.csv.gz from GEO series GSE289721 "
            "into data/ and extract the tar into data/gse289721/.")
    import anndata as ad
    if cache.exists():
        return ad.read_h5ad(cache)
    import numpy as np
    import pandas as pd
    from scipy.io import mmread
    from scipy import sparse
    ref = pd.read_csv(ref_p)
    g2t = dict(zip(ref["id"], ref["target_gene_name"]))
    blocks, obs_frames = [], []
    matrices = sorted(raw_dir.glob("*_matrix.mtx.gz"))
    expected = {"SS001", "SS002", "AS001", "AS002"}
    if {p.name.split("_")[1] for p in matrices} != expected or len(matrices) != len(expected):
        raise ValueError("expected one expression matrix from each of the four GSE289721 libraries")
    var_names = None
    for mtx_p in matrices:
        stem = mtx_p.name.replace("_matrix.mtx.gz", "")
        feats = pd.read_csv(raw_dir / f"{stem}_features.tsv.gz", sep="\t",
                            header=None, names=["id", "name", "type"])
        barcodes = pd.read_csv(raw_dir / f"{stem}_barcodes.tsv.gz",
                               sep="\t", header=None)[0].astype(str)
        M = mmread(str(mtx_p)).tocsc()
        guide_rows = np.where(feats["type"].values == "CRISPR Guide Capture")[0]
        gene_rows = np.where(feats["type"].values == "Gene Expression")[0]
        G = M[guide_rows, :].toarray().astype(float)
        tot, am, mx = G.sum(0), G.argmax(0), G.max(0)
        ok = (tot >= 3) & (mx >= 0.5 * np.maximum(tot, 1))
        guide_ids = feats["id"].values[guide_rows]
        targets = np.array([g2t.get(guide_ids[i], "Unassigned") for i in am])
        targets = np.where(ok, targets, "Unassigned")
        X = M[gene_rows, :].T.tocsr()[ok]
        obs = pd.DataFrame({
            "target": targets[ok],
            "library": stem.split("_", 1)[1],
            "n_guide_umi": tot[ok].astype(int),
        }, index=[f"{stem}:{b}" for b in barcodes[ok]])
        blocks.append(X)
        obs_frames.append(obs)
        gene_ids = feats["id"].values[gene_rows]
        if var_names is not None and not np.array_equal(var_names, gene_ids):
            raise ValueError(f"gene identifiers or ordering differ in {stem}")
        var_names = gene_ids
    X = sparse.vstack(blocks).tocsr()
    obs = pd.concat(obs_frames)
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = [str(v) for v in var_names]
    adata.obs["target"] = adata.obs["target"].astype(str)
    publish_h5ad(adata, cache)
    return adata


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
