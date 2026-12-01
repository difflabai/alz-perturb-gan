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
