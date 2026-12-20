"""Condition on the same learned artificial scores. Break all test associations."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import retest_control as c
import retest_fit as f


def null_eval(q, groups, y, k, seed=20261221, n=1024):
    """Shuffle test labels within each series and score every method together."""
    rng = np.random.default_rng(seed)
    if (
        len(q) != len(groups)
        or len(q) != len(y)
        or y.dtype != bool
        or not np.isfinite(q).all()
    ):
        raise ValueError("Bad synthetic score or group")
    h = np.zeros((n, q.shape[1]), int)
    order = np.zeros_like(h, dtype=float)
    denom = 0
    for g in sorted(set(groups)):
        x = q[groups == g]
        a = y[groups == g]
        p = int(a.sum())
        if not 0 < p < len(a) or not 0 < k < len(a):
            raise ValueError("Invalid control")
        swap = rng.permuted(np.tile(a, (n, 1)), axis=1)
        if not np.all(swap.sum(1) == p):
            raise ValueError("Number of positives changed")
        h += swap[:, np.argsort(-x, axis=0, kind="stable")[:k]].sum(1)
        order += swap.astype(float) @ rankdata(x, axis=0) - p * (p + 1) / 2
        denom += p * (len(a) - p)
    return h, order / denom


def run(check):
    t, x, _, truth, shuffle = c.sample()
    diag = []
    for key, y in [("known", truth), ("shuffled", shuffle)]:
        old = f.P
        try:
            f.P = c.P / "simulation"
            params, _ = f.train(
                t.iloc[:800],
                x[:800],
                y[:800],
                x[800:],
                f.PRIMARY,
                "synthetic-" + key,
                False,
                True,
            )
        finally:
            f.P = old
        q = x[800:] @ params.T
        hits, correct = null_eval(q, t.fold.to_numpy()[800:], truth[800:], f.K)
        for j, rule in enumerate(f.BANK):
            z = {"training": key, "rule": rule}
            for name, b in [("hits", hits), ("correct", correct)]:
                a = b[:, j]
                z[name] = a.mean()
                z[name + "_low"], z[name + "_high"] = np.quantile(a, [0.025, 0.975])
            diag.append(z)
    out = pd.DataFrame(diag)
    if (out.hits - 2).abs().max() > 0.2 or (out.correct - 0.5).abs().max() > 0.01:
        raise ValueError("Unexpected random-label signal")
    c.save("synthetic_null.csv", out, check)
    print(out.loc[out.rule.eq(f.PG)].round(4).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
