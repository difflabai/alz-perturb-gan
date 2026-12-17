"""Construct source features. Only labels for development comparisons are read here."""

import argparse

import numpy as np
import pandas as pd

from catalog import FEATURES, STUDY, TECH, inventory, panel, read, save, signals
from layout import Graph, references


def relevant(t, cols):
    return {
        (k, d, p)
        for c in cols
        for k, d, p in t[[c[0], "dose", c[1]]].itertuples(index=False, name=None)
    }


def io(filename):
    return read("plate_references/" + filename + ".csv.gz")


def make(check=False):
    b = panel()
    av = b.set_index("key")[FEATURES[TECH:]]
    a = io("pairs")
    dev = inventory(b, True)
    test = inventory(b, False)
    dv = signals(dev, True)
    reserved = a[a.fold.eq(-1)]
    tx = signals(test, False, relevant(reserved, [("left", "a"), ("right", "b")]))
    if (
        set(tx) & set(dv)
        or len(av.columns) != 6
        or not np.isfinite(av.to_numpy()).all()
    ):
        raise ValueError("Input mismatch")
    target = np.full(len(a), np.nan)
    measured = np.full((len(a), TECH), np.nan)
    for (fold, dose, cell), rows in a.groupby(["fold", "dose", "cell"]):
        values = dv if fold >= 0 else tx
        pool = dev[dev.fold.ne(fold) & dev.pert_dose.eq(dose) & dev.cell.eq(cell)]
        refs = references(pool)
        if set(refs) & (set(rows.left) | set(rows.right)):
            raise ValueError("Reference leakage")
        for hide, t in rows.groupby("held"):
            g = Graph(refs, hide)
            offset = g.solve(dose, dv)
            delta = {}
            for r in t.itertuples():
                if (
                    hide in (r.a, r.b)
                    or hide in offset
                    or g.component[r.a] != g.component[r.b]
                ):
                    raise ValueError("Invalid connection")
                v = values[r.left, dose, r.a] - values[r.right, dose, r.b]
                corrected = v - (offset[r.a] - offset[r.b])
                if (r.a, r.b) not in delta:
                    ids = sorted(g.at[r.a] & g.at[r.b])
                    assert len(ids) == r.direct
                    delta[r.a, r.b] = (
                        np.mean(
                            [dv[k, dose, r.a] - dv[k, dose, r.b] for k in ids], axis=0
                        )
                        if ids
                        else np.zeros(4)
                    )
                direct = v - delta[r.a, r.b]
                measured[r.Index] = [*v, *corrected, direct[0], direct[2]]
                if fold >= 0:
                    target[r.Index] = (
                        dv[r.left, dose, hide][0] - dv[r.right, dose, hide][0]
                    )
    gap = av.loc[a.left].to_numpy() - av.loc[a.right].to_numpy()
    table = pd.DataFrame(np.c_[measured, gap], columns=FEATURES)
    if (
        not np.array_equal(np.isfinite(target), a.fold.ge(0))
        or not np.isfinite(table.to_numpy()).all()
    ):
        raise ValueError("Input or development label missing")
    save("inputs.csv.gz", table, check)
    save(
        "development.csv.gz",
        pd.DataFrame(
            {"row": np.where(a.fold.ge(0))[0], "margin": target[np.isfinite(target)]}
        ),
        check,
    )
    print(
        STUDY, "inputs", table.shape, "observed for training", np.isfinite(target).sum()
    )


def weights(a):
    n = len(a)
    key = np.r_[a.left.to_numpy(), a.right.to_numpy()]
    x = pd.DataFrame({"key": key, "dose": np.tile(a.dose, 2)})
    m = x.groupby(["key", "dose"]).key.transform("size")
    k = x.groupby("key").dose.transform("nunique")
    w = 1 / (m * k)
    if not np.allclose(w.groupby(x.key).sum(), 1):
        raise ValueError("Unbalanced")
    return w.to_numpy().reshape(2, n).sum(0)


def features():
    a = io("pairs")
    x = io("inputs")
    tr = io("development")
    if (
        not np.array_equal(tr.row, a.index[a.fold.ge(0)])
        or len(x) != len(a)
        or list(x) != FEATURES
    ):
        raise ValueError("Labels or inputs out of order")
    y = np.full(len(a), np.nan)
    y[tr.row] = np.sign(tr.margin)
    return a, np.tanh(10 * x.to_numpy()), y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
