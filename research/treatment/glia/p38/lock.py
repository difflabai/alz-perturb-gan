"""Freeze existing human disease scores independent of any treatment observations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "current_v17"
HASH = {
    "directions.csv": "54e3315febde11c65888eb6360e3018339c6a232a51a75abeefadbaea78d0efa",
    "independent_directions.csv": "9bf4610661c3c16463b0660df1d55430802dbcdc6997a690bd009a6125f01009",
    "mean_differences.csv.gz": "de25aa37a55a0cf3caf8ece843d39e2dc4db42ff2da36287454d2c2ec801edb3",
}


def frame(n):
    p = MODELS / n
    if hashlib.sha256(p.read_bytes()).hexdigest() != HASH[n]:
        raise ValueError(p)
    x = pd.read_csv(p, index_col="gene")
    assert x.index.is_unique and not x.index.isna().any() and np.isfinite(x).all().all()
    return x


def scores():
    a, b, c = (frame(n) for n in HASH)
    assert len(a) == len(b) == 280 and a.index.equals(b.index)
    assert set(a.index) <= set(c.index)
    models = a.filter(regex="-(22|251)$")
    baseline = a.filter(regex="-empirical$")
    assert models.shape[1] == b.shape[1] == 6 and baseline.shape[1] == c.shape[1] == 3
    assert set(b.columns) == set(models.columns)
    for x in [models, b, baseline]:
        np.testing.assert_allclose(np.linalg.norm(x, axis=0), 1, atol=1e-7)
    return pd.DataFrame(
        {
            "conditional": models.mean(axis=1),
            "separate": b.mean(axis=1),
            "empirical": baseline.mean(axis=1),
            "direct": c.loc[a.index].mean(axis=1),
        }
    ), c.mean(axis=1).rename("full")


def save(file, x, write):
    path = HERE / file
    txt = x.to_csv(index=False, lineterminator="\n", float_format="%.11g")
    if write:
        path.write_text(txt)
    elif path.read_text() != txt:
        raise ValueError(file + " differs from committed analysis")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    matched, full = scores()
    save("frozen.csv", matched.reset_index(), args.write)
    save(
        "freeze.csv",
        pd.DataFrame({"path": list(HASH), "sha256": list(HASH.values())}),
        args.write,
    )
    print(matched.shape, full.shape)
