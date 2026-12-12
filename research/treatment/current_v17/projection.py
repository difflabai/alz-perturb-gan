"""Fold-local RNA compression for a whole-donor evaluation."""

import numpy as np
from sklearn.decomposition import PCA

from v17 import DIM, Space


def projection(x, donor, train):
    """Pick 256 genes by variance among training observations. Fit eight standardized PCs."""
    inside = np.isin(donor, train)
    assert len(x) == len(donor) and inside.any() and not inside.all()
    subset = x.iloc[inside].to_numpy(dtype=float)
    assert np.isfinite(subset).all()
    panel = np.argsort(-subset.var(axis=0), kind="stable")[:256]
    pca = PCA(n_components=DIM, svd_solver="full").fit(subset[:, panel])
    scale = np.sqrt(pca.explained_variance_)
    assert np.all(scale > 1e-8)
    return x.columns[panel].to_numpy(dtype=str), pca.mean_, pca.components_.T / scale


def reduced(name, matrix, labels, donor, train, test, *, endpoint_rows=None):
    subset = (
        np.ones(len(matrix), dtype=bool) if endpoint_rows is None else endpoint_rows
    )
    genes, mean, dual = projection(matrix, donor, train)
    coord = (matrix.loc[:, genes].to_numpy(dtype=float) - mean) @ dual
    space = Space(
        name,
        coord[subset].astype(np.float32),
        labels[subset],
        donor[subset],
        train,
        test,
        genes,
        dual,
    )
    space.validate()
    return space, mean
