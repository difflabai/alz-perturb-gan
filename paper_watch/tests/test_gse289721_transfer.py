"""Data-free checks for held-out-library comparisons."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from alztest.gse289721_transfer import CONTROL, project_fold, score_fold


def test_holdout_cannot_change_gene_selection_or_training_coordinates():
    rng = np.random.default_rng(2)
    x = rng.poisson(3, (60, 10))
    train = np.arange(60) < 40
    before, genes = project_fold(csr_matrix(x), train, 7, 3)
    x[~train, -1] += 90000
    after, changed_genes = project_fold(csr_matrix(x), train, 7, 3)
    np.testing.assert_array_equal(genes, changed_genes)
    np.testing.assert_allclose(before[train], after[train], atol=1e-6)
    np.testing.assert_allclose(before[train].std(axis=0), 1, atol=1e-5)


def test_matching_shift_recovers_signal_across_large_library_offsets():
    coords, libs, labels = [], [], []
    targets = ("first", "second")
    for idx, lib in enumerate(("train1", "train2", "held")):
        for target, shift in zip((CONTROL, *targets), ((0, 0), (4, 0), (0, 5))):
            for noise in (-1, 0, 1):
                coords.append(np.array(shift) + [50 * idx + noise, -10 * idx])
                labels.append(target)
                libs.append(lib)
    result = score_fold(np.array(coords), np.array(libs), np.array(labels), "held", targets, 256, 3)
    assert result["training_libraries"] == ["train1", "train2"]
    assert result["means_across_targets"]["rank"] == 1
    assert result["means_across_targets"]["sq_error_matched"] == pytest.approx(0)
    assert result["means_across_targets"]["sq_error_other_targets"] > 0
    for row in result["per_target"]:
        assert row["energy_u_matched"] < row["energy_u_zero"]


def test_missing_library_target_fails_explicitly():
    coords = np.arange(16).reshape(8, 2)
    libs = np.repeat(("a", "b"), 4)
    labels = np.tile((CONTROL, CONTROL, "x", "x"), 2)
    with pytest.raises(ValueError, match="a/y"):
        score_fold(coords, libs, labels, "a", ("x", "y"), 16, 1)


def test_both_libraries_of_an_experiment_are_excluded_from_fitting():
    from types import SimpleNamespace

    import pandas as pd

    from alztest.gse289721_transfer import evaluate

    libs = np.repeat(["AS001", "AS002", "SS001", "SS002"], 12)
    targets = np.tile(np.repeat([CONTROL, "x", "y"], 4), 4)
    counts = csr_matrix(np.random.default_rng(1).poisson(5, (48, 8)))
    matrix = SimpleNamespace(X=counts, obs=pd.DataFrame({"library": libs, "target": targets}))
    result = evaluate(matrix, n_genes=6, n_pcs=2, targets=("x", "y"), holdout="experiment")
    for fold in result["folds"]:
        held = fold["held_out_library"]
        assert len(fold["training_libraries"]) == 2
        assert all(lib[:2] != held[:2] for lib in fold["training_libraries"])


def test_loader_retries_an_interrupted_cache_build(tmp_path, monkeypatch):
    import gzip

    ad = pytest.importorskip("anndata")
    from scipy.io import mmwrite
    from alztest import data

    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    raw = tmp_path / "gse289721"
    raw.mkdir()
    with gzip.open(tmp_path / "feature_ref4.csv.gz", "wt") as file:
        file.write("id,target_gene_name\nguide,target\n")
    for lib in ["AS001", "AS002", "SS001", "SS002"]:
        with gzip.open(raw / f"test_{lib}_features.tsv.gz", "wt") as file:
            file.write("gene\tgene\tGene Expression\nguide\tguide\tCRISPR Guide Capture\n")
        with gzip.open(raw / f"test_{lib}_barcodes.tsv.gz", "wt") as file:
            file.write("cell1\n")
        with gzip.open(raw / f"test_{lib}_matrix.mtx.gz", "wb") as file:
            mmwrite(file, csr_matrix([[6], [4]]))

    def interrupted(self, path):
        path.write_bytes(b"partial")
        raise OSError("interrupted")

    cache = tmp_path / "gse289721_perturbseq.h5ad"
    with monkeypatch.context() as patch:
        patch.setattr(ad.AnnData, "write_h5ad", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            data.load_gse289721()
    assert not cache.exists()
    assert data.load_gse289721().shape == (4, 1)
    assert cache.is_file() and data.load_gse289721().shape == (4, 1)
