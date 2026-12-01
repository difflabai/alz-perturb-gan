import numpy as np
import pytest

from alztest.lysodam import DAM, LYSO, donor_scores, donor_split


def test_common_reference_preserves_donor_shift_and_disjoint_cell_halves():
    rng = np.random.default_rng(42)
    donors = np.repeat(np.arange(8), 60)
    labels = np.where(donors < 4, "control", "Alzheimer")
    matrix = rng.normal(size=(len(labels), len(LYSO) + len(DAM)))
    eligible, fit = donor_split(donors, labels)
    scores = donor_scores(matrix, eligible, fit, seed=0, n_lyso=len(LYSO))
    assert len(fit) == 2
    assert len(scores["control"]) == 2
    assert len(scores["Alzheimer"]) == 4
    # Shift every AD cell in the same coordinates, keeping fit controls fixed.
    matrix[labels == "Alzheimer"] += 10
    shifted = donor_scores(matrix, eligible, fit, seed=0, n_lyso=len(LYSO))
    np.testing.assert_array_equal(shifted["control"], scores["control"])
    assert np.all(shifted["Alzheimer"][:, 0] > scores["Alzheimer"][:, 0] + 8)
    np.testing.assert_allclose(shifted["Alzheimer"][:, 1:], scores["Alzheimer"][:, 1:])

    # With exactly 50 cells, modifying only a donor's 25-cell distance draw
    # cannot alter its coupling on the held-out 25 cells.
    subset = {d: (label, rows[:50]) for d, (label, rows) in eligible.items()}
    before = donor_scores(matrix, subset, fit, seed=0, n_lyso=len(LYSO))
    draws = np.random.default_rng(0)
    for donor, (_, rows) in subset.items():
        chosen = draws.choice(rows, 50, replace=False)
        if donor == 4:
            matrix[chosen[:25], :len(LYSO)] *= 2
    after = donor_scores(matrix, subset, fit, seed=0, n_lyso=len(LYSO))
    assert before["Alzheimer"][0, 1] != after["Alzheimer"][0, 1]
    assert before["Alzheimer"][0, 2] == after["Alzheimer"][0, 2]


def test_rejects_conflicting_diagnosis_for_same_donor():
    with pytest.raises(ValueError, match="inconsistent diagnosis"):
        donor_split(np.array([1, 1]), np.array(["control", "Alzheimer"]))
