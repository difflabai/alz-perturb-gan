"""Construct matched continuous forecasts within each split using training responses only."""

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata

from repeat_measures import unit
from retest_roster import DOSE, inner, split

STATIC = ["Direct", "Compressed", "Generated", "Solvent"]
PROFILE = [
    "RNA 0.1",
    "RNA 1",
    "RNA 10",
    "RNA event",
    "RNA ranks",
    "RNA quadratic",
    "RNA cubic",
    "RNA signs",
    "RNA size",
    "RNA neighbors",
]
OTHER = ["Chemical ridge", "First and level"]
FEATURES = STATIC + PROFILE + OTHER
GROUPS = [
    FEATURES,
    STATIC,
    PROFILE,
    OTHER,
    PROFILE[:3],
    PROFILE[3:7],
    PROFILE[7:],
    STATIC[:3],
]


def base_graph(x):
    a = unit(x)
    return (a, unit(np.sign(a)), unit(np.abs(a)))


def normalized(x):
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid inputs")
    return (rankdata(x, method="average", axis=0) - 0.5) / len(x)


def ridge(k, z, y, strength=1.0):
    if len(y) != len(k) or strength <= 0:
        raise ValueError("Invalid kernel")
    mu = k.mean(0)
    a = k - mu[None, :] - mu[:, None] + mu.mean()
    a[np.diag_indices_from(a)] += strength
    b = z - mu[None, :] - z.mean(1)[:, None] + mu.mean()
    return b @ solve(a, y - y.mean(0), assume_a="pos", check_finite=True) + y.mean(0)


def close(z, y):
    if not np.isfinite(z).all() or z.shape[1] < 3:
        raise ValueError("Missing neighbors")
    score = np.partition(z, -3, axis=1)[:, [-3]]
    first = z > score
    ties = z == score
    w = first + ties * ((3 - first.sum(1)) / ties.sum(1))[:, None]
    np.testing.assert_allclose(w.sum(1), 3)
    return w @ y / 3


def line(x, z, y):
    mu = x.mean(0)
    a = x - mu
    return (z - mu) @ solve(
        a.T @ a + np.eye(a.shape[1]), a.T @ (y - y.mean(0)), assume_a="pos"
    ) + y.mean(0)


def measure(first):
    columns = ["direct", "projected", "generated", "adjusted"]
    a = first[columns].to_numpy()
    if not np.isfinite(a[:, :3]).all():
        raise ValueError("Missing direct observation")
    z = normalized(a[:, :3])
    v = np.full(len(a), 0.5)
    b = np.isfinite(a[:, 3])
    if b.any():
        v[b] = normalized(a[b, 3, None]).ravel()
    return np.column_stack([z, v])


class Panel:
    def __init__(self, t, first, raw, chem, cut):
        self.t = t
        self.first = first
        self.views = base_graph(raw)
        self.chemical = chem
        self.cut = float(cut)
        self.x = np.column_stack(
            [first.direct.to_numpy(), np.log10(t[DOSE].to_numpy())]
        )
        if (
            self.chemical.shape != (len(t), len(t))
            or not first.key.equals(t.key)
            or not np.isfinite(self.x).all()
        ):
            raise ValueError("Misalignment")

    def predict(self, train, test, y):
        fi = np.flatnonzero(train)
        te = np.flatnonzero(test)
        if (
            len(fi) != len(y)
            or len(y) < 4
            or not len(te)
            or set(fi) & set(te)
            or not np.isfinite(y).all()
        ):
            raise ValueError("Wrong training labels")

        def kernel(v):
            a = v[fi]
            return a @ a.T, v[te] @ a.T

        def extra(v):
            return ridge(*kernel(v), y)

        k, z = kernel(self.views[0])
        labels = np.column_stack(
            [y, (y > self.cut).astype(float), (rankdata(y) - 0.5) / len(y)]
        )
        scores = ridge(k, z, labels)
        base = measure(self.first.iloc[te])
        rest = np.column_stack(
            [
                ridge(k, z, y, 0.1),
                scores[:, 0],
                ridge(k, z, y, 10),
                scores[:, 1:],
                ridge(k * k, z * z, y),
                ridge(k**3, z**3, y),
                extra(self.views[1]),
                extra(self.views[2]),
                close(z, y),
                ridge(self.chemical[np.ix_(fi, fi)], self.chemical[np.ix_(te, fi)], y),
                line(self.x[fi], self.x[te], y),
            ]
        )
        if rest.shape != (len(te), 12):
            raise ValueError("Wrong features")
        return np.column_stack([base, normalized(rest)])

    def features(self, labels, k, f):
        t = self.t
        tr, te = split(t, k, f)
        x = np.full((len(t), len(FEATURES)), np.nan)
        for g in sorted(set(t.fold[tr])):
            fit, test = inner(t, tr, g)
            x[test] = self.predict(fit, test, labels[fit])
        z = self.predict(tr, te, labels[tr])
        if (
            not np.isfinite(x[tr]).all()
            or not np.isfinite(z).all()
            or np.isfinite(x[~tr]).any()
        ):
            raise ValueError("Missing inputs")
        return tr, te, x[tr], z


def predictors(t, first, raw, chem, cut):
    if len(set(FEATURES)) != 16 or len(GROUPS) != 8:
        raise ValueError("Missing search features")
    return Panel(t, first, raw, chem, cut)
