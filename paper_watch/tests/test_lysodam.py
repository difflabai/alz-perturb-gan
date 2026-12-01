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


def test_seaad_regions_share_control_partition_and_count_each_donor_once():
    from alztest.lysodam_seaad_donors import pooled_donors

    rng = np.random.default_rng(10)
    matrix = rng.normal(size=(20 * 25, len(LYSO + DAM)))
    eligible = {d: ("control" if d < 12 else "Alzheimer", np.arange(d * 25, (d + 1) * 25))
                for d in range(20)}
    region = matrix, LYSO + DAM, eligible
    result = pooled_donors({"AnG": region, "LEC": region}, LYSO + DAM)
    for row in result:
        assert row["fit_control_donors"] == 6
        assert row["Not AD/Low"]["donors"] == 6
        assert row["High"]["donors"] == 8
        assert row["donors_scored_in_both_regions"] == 14
        for label in ("Not AD/Low", "High"):
            region_rho = row["regions"]["AnG"][label]["covariance_rho"]
            assert region_rho == row["regions"]["LEC"][label]["covariance_rho"]
            assert region_rho == pytest.approx(row[label]["covariance_rho"])


def test_zero_reference_marker_is_reported_in_seaad_primary_and_sensitivity():
    from alztest.lysodam_seaad_donors import pooled_donors

    rng = np.random.default_rng(53)
    matrix = rng.normal(size=(16 * 25, len(LYSO + DAM)))
    eligible = {d: ("control" if d < 10 else "Alzheimer", np.arange(d * 25, (d + 1) * 25))
                for d in range(16)}
    matrix[:, 0] = 0
    region = {"AnG": (matrix, LYSO + DAM, eligible)}
    for row in pooled_donors(region, LYSO + DAM):
        assert row["markers_by_region"] == {"AnG": [LYSO[0]]}
        assert "coupling_difference" not in row
    for row in pooled_donors(region, LYSO + DAM, full_reference_scale=True):
        assert row["regions"]["AnG"]["absent_in_reference"] == [LYSO[0]]
        assert row["High"]["donors"] == 6
