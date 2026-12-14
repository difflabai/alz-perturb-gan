"""Use matched single-class projections in a fixed, previously scored disease space."""

import numpy as np
import pandas as pd


def insert(original, separate):
    """Keep each fold's genes, scaling and controls. Verify both seeds before replacing."""
    assert original.index.is_unique and separate.index.is_unique
    cols = original.filter(regex=r"-(22|251)$").columns
    assert len(cols) in (6, 8) and set(cols) == set(separate)
    assert set(separate.index) <= set(original.index)
    projected = separate.reindex(original.index, fill_value=0)
    assert np.isfinite(projected.to_numpy()).all()
    np.testing.assert_allclose(np.linalg.norm(projected, axis=0), 1, atol=1e-7)
    for col in cols:
        mask = original[col.rsplit("-", 1)[0] + "-empirical"].ne(0)
        assert mask.sum() == 256 and mask.equals(projected[col].ne(0))
    merged = original.copy()
    merged[cols] = projected[cols]
    return merged


def alternative(folder):
    orig, alt = [
        pd.read_csv(folder / name, index_col="gene")
        for name in ("directions.csv", "independent_directions.csv")
    ]
    return insert(orig, alt)
