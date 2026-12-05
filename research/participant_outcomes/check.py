"""Check that reserved outcomes and arm labels cannot change a fold's training arrays."""

import numpy as np
from cohort import FEATURES
from data import participants
from model import fold_data


def verify_separation():
    data = participants()
    if data.key.duplicated().any():
        raise ValueError("one study identifier mapped to multiple patients")
    for fold in range(5):
        held = data.fold.eq(fold)
        changed = data.copy()
        changed["arm"] = 1 - changed.arm
        if "outcome" in changed:
            changed.loc[held, "outcome"] = -1000.0
        else:
            changed.loc[held, "time"] = 1.0
            changed.loc[held, "fracture"] = 1.0
        original = fold_data(data, fold)
        altered = fold_data(changed, fold)
        assert set(original[3].key).isdisjoint(original[4].key)
        for before, after in zip(original[:3], altered[:3]):
            np.testing.assert_array_equal(before, after)
        changed.loc[held, FEATURES[0]] += 500.0
        shifted = fold_data(changed, fold)
        np.testing.assert_array_equal(original[0], shifted[0])
        np.testing.assert_array_equal(original[1], shifted[1])
        assert not np.array_equal(original[2], shifted[2])


if __name__ == "__main__":
    verify_separation()
    print("Verified separation in all five participant folds.")
