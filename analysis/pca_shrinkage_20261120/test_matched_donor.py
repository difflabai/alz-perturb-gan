"""Small paired-data checks for the role effect estimated across one repeat."""
import numpy as np
import pytest

from matched_donor import fixed_effect


def test_matched_effect_removes_donor_and_unequal_fold_offsets():
    held = np.eye(3)[[0, 0, 0, 1, 1, 2]].T
    donor = np.arange(6)[None, :, None]
    fold = np.array([1, -2, 9])[:, None, None]
    effect = np.array([-.14, .08])
    values = donor + fold + held[..., None] * effect
    np.testing.assert_allclose(fixed_effect(held, values), effect)
    held[1, 0] = 1
    with pytest.raises(ValueError, match="once"):
        fixed_effect(held, values)
