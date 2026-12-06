"""Verify that changing all intervention measurements leaves the training rows intact."""

import numpy as np
import pandas as pd
from cohort import CONTROL

from records import development, participants


def main():
    data = participants()
    controls, margins, groups, cut = development(data)
    changed = data.copy()
    intervention = changed.arm != CONTROL
    changed.loc[intervention, ["baseline", "margin"]] = np.nan
    other, other_margins, other_groups, other_cut = development(changed)
    pd.testing.assert_frame_equal(controls, other)
    np.testing.assert_array_equal(margins, other_margins)
    np.testing.assert_array_equal(groups, other_groups)
    if cut != other_cut or set(controls.index) & set(data.index[intervention]):
        raise ValueError("Intervention data entered comparator training")


if __name__ == "__main__":
    main()
