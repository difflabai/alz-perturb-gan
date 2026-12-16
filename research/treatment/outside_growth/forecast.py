"""Predict warnings at measured lab levels. No EPA response field is an input."""

import argparse
import sys
from contextlib import chdir
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "growth_transfer"
sys.path.insert(0, str(BASE))
from locked import verify_freeze
from results_io import join, read


def queries(levels, features, families, training):
    # Reuse both nearest-neighbor passes in the previous transfer test.
    # The GDSC prefix encodes two zero source indicators, not data provenance.
    if len(
        set(training.family) & set(families.loc[families.role == "listed", "family"])
    ):
        raise ValueError("family leak")
    panel = levels[levels.lines >= 3][["key", "level"]].copy()
    if panel.duplicated().any() or not panel.level.gt(0).all():
        raise ValueError("duplicate or invalid level")
    f = families.loc[
        families.role == "listed", ["key", "name", "family", "role", "sites"]
    ]
    possible = panel.merge(f, on="key", validate="m:1").assign(source="GDSC-TOX21")
    if features.n.min() < 100:
        raise ValueError("PRISM coverage")
    q = join(possible, features)
    if (
        q.duplicated(["key", "prism_level"]).any()
        or q.duplicated(["key", "level"]).any()
    ):
        raise ValueError("reused")
    return q.sort_values(["key", "level"], ignore_index=True)


def frame(q, fraction, check):
    path = HERE / f"predictions_{fraction}.csv.gz"
    if check:
        old = read(path)
        pd.testing.assert_frame_equal(
            q, old, check_dtype=False, check_exact=False, rtol=2e-10, atol=2e-10
        )
    else:
        q.to_csv(
            path,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )


def run(levels, check=True, trial=False):
    with chdir(BASE):
        import model as m

        verify_freeze()
        d = m.getdata()
        q = queries(
            levels, read("prism_features.csv.gz"), read("families.csv"), d[d.cv >= 0]
        )
        training = [*m.KEY, "family", "sites", "name", "role"]
        t = pd.concat(
            [d, q[training].assign(test="EPA", order=-1, cv=-1)], ignore_index=True
        )
        if t.duplicated(m.KEY).any() or set(t[t.cv >= 0].family) & set(q.family):
            raise ValueError("test partition")
        keys = pd.Index(sorted(t.key.unique()))
        z = m.vector_data(keys)
        ix = keys.get_indexer(t.key)
        x, cols = m.tabular(t)
        ndev = t[t.cv >= 0].family.nunique()
        te = np.flatnonzero(t.cv < 0)
        extra = t.test.iloc[te].eq("EPA").to_numpy()
        for frac in m.FRACTIONS:
            tr = np.flatnonzero((t.cv >= 0) & (t.order < round(ndev * frac / 100)))
            b = m.fit(t, tr, te, z, ix, x, cols)
            w = read(f"weights_{frac}.csv").set_index("method")
            if (
                list(w[m.COMP].index[:16]) != m.COMP
                or not w.index.is_unique
                or not w.fraction.eq(frac).all()
            ):
                raise ValueError("weights")
            pred = np.clip(b @ w[m.COMP].to_numpy().T + w.intercept.to_numpy(), 0, 1)
            # Verify all predictions, not just the primary model, on the old tests.
            old = read(f"predictions_{frac}.csv.gz")
            first = t.iloc[te[~extra]][m.KEY].reset_index(drop=True)
            sort = first.sort_values(m.KEY).index
            old = old.sort_values(m.KEY, ignore_index=True)
            pd.testing.assert_frame_equal(
                first.iloc[sort].reset_index(drop=True),
                old[m.KEY],
                check_exact=False,
                rtol=1e-12,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                pred[~extra][sort], old[w.index], rtol=2e-10, atol=2e-10
            )
            zq = q.rename(columns={"median": "prism_median"}).copy()
            zq["source"] = "TOX21"
            zq[w.index] = pred[extra]
            if not trial:
                frame(zq, frac, check)
            print(
                frac,
                len(tr),
                len(old),
                len(w),
                len(zq),
                "levels",
                zq.key.nunique(),
                "parents",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(read(HERE / "grid.csv.gz"), not ap.parse_args().write)
