"""Recreate the fitted coordinates and all eligible gene measurements."""

import numpy as np

from inputs import donors, spaces
from v17 import HERE

BASE = HERE


def setups(folder):
    x, *_ = donors(folder)
    for s in spaces(folder):
        assert np.array_equal(s.donor, np.arange(len(x)))
        mask = np.isin(s.donor, s.train)
        xx = x.loc[:, s.genes].values
        z = (xx - xx[mask].mean(0)) @ s.dual
        yield s, x, z, mask, np.arange(len(x))
