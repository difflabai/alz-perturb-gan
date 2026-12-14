"""Compare the real cocktail with alternative pairs, always against the one observed culture response."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cocktail import (
    FULL,
    KNOWN,
    NEW,
    SIZES,
    average,
    chemical,
    curve,
    expand,
    extras,
    fitmeans,
    join,
    language,
    loaded,
    predict,
    prompts,
    raw,
    tensor_digest,
)
from stimulation import (
    ACTIVITY,
    HERE,
    MIX,
    PANEL,
    A,
    B,
    measured,
    predictions,
    read,
    save,
    unit,
)


def prepare(data):
    more, extra, meta = extras(data)
    if meta.unknown.sum():
        raise ValueError("Coverage")
    extra.update(prompts(more, "replay", None, False))
    base = loaded("alz")
    t, order, excluded = expand(base, more)
    x = join(chemical("alz", base) | language("alz", base), extra, order)
    meta, rna = raw(False)
    if meta["alz"].test.any() or set(meta["alz"].use) != {"target"}:
        raise ValueError("Held outcomes")
    y = average(rna, meta["alz"], t.key, "target")
    cases = set(NEW) | set(KNOWN)
    control = t.key.isin(base.key[base.test]) & ~t.family.isin(excluded)
    chosen = t.key.isin(cases)
    q = np.flatnonzero(chosen | control)
    if (
        chosen.sum() != 6
        or not t.test.iloc[q].all()
        or set(t.key[control]) & cases
        or not np.isnan(y[control]).all()
    ):
        raise ValueError("Bad test")
    key = t.iloc[q][["key", "family", "name"]].reset_index(drop=True)
    key["comparison"] = control.iloc[q].to_numpy()
    return x, t, q, key, y, rna.columns


def pairings(key, unique):
    b = key[key.comparison]
    if unique:
        b = b.drop_duplicates("family", keep="first")
    a = key.index[key.key.eq(A)].item()
    r = key.index[key.key.eq(B)].item()
    idx = b.index.to_numpy()
    i, j = np.triu_indices(len(idx), 1)
    mask = b.family.to_numpy()[i] != b.family.to_numpy()[j]
    if (
        set(b.family) & set(key.family[~key.comparison])
        or not len(idx)
        or not mask.any()
    ):
        raise ValueError("Comparison families")
    return {
        "observed": (np.array([a]), np.array([r])),
        "replace forskolin": (idx, np.full_like(idx, r)),
        "replace rolipram": (np.full_like(idx, a), idx),
        "replace both": (idx[i[mask]], idx[j[mask]]),
    }


def responses(profiles, axis, ij):
    i, j = ij
    z = unit(profiles)
    norm = np.linalg.norm(z, axis=1)
    length = np.sqrt(np.maximum(0.0, 2.0 + 2.0 * np.sum(z[i] * z[j], axis=1)))
    valid = (norm[i] > 0.9) & (norm[j] > 0.9) & (length > 1e-6)
    proj = z @ axis.T
    return np.divide(
        proj[i] + proj[j],
        length[:, None],
        out=np.full((len(i), len(axis)), np.nan),
        where=valid[:, None],
    )


def counts(case, control):
    n = len(control)
    if not np.isfinite(control).all() or not np.isfinite(case):
        return {
            "n": n,
            "available": int(np.isfinite(control).sum()),
            "at_least": None,
            "rank": None,
            "fraction_worse": None,
            "background_mean": None,
            "median": None,
            "p95": None,
            "passes": False,
        }
    better = int(np.sum(control >= case - 1e-12))
    return {
        "n": n,
        "available": n,
        "at_least": better,
        "rank": 1 + better,
        "fraction_worse": 1 - better / n,
        "background_mean": control.mean(),
        "median": np.median(control),
        "p95": np.quantile(control, 0.95),
        "passes": bool(case > 0 and 20 * better <= n),
    }


def outcomes(data, genes):
    _, counts = read(data / "pdeair")
    land = genes.intersection(counts.index)
    sets = {}
    for i, panel in enumerate(PANEL):
        gx = land[~land.isin(ACTIVITY)] if i else land
        if len(gx) != (936 if i == 0 else 933):
            raise ValueError("Different panel")
        contrast, _, loo = measured(counts.loc[gx].to_numpy())
        sets[panel] = (gx, unit(np.vstack([contrast[-1], loo])))
    return sets


def run(data, write):
    names, archive, _ref = predictions(HERE / "forecasts.csv.gz")
    x, t, q, key, y, genes = prepare(data)
    print(len(key), "includes", int(key.comparison.sum()), "controls", flush=True)
    save("background.csv", key, write)
    idx0 = genes.get_indexer(archive.index)
    if (idx0 < 0).any():
        raise ValueError("Landmarks")
    controls = {
        tag: pairings(key, flag)
        for tag, flag in [("all", False), ("one per family", True)]
    }
    tests = outcomes(data, archive.index)
    initial = pd.read_csv(
        HERE / "cosines.csv", float_precision="round_trip", dtype={"size": str}
    )
    initial = initial.loc[initial["input"] == MIX].set_index(
        ["method", "size", "mode", "panel"], verify_integrity=True
    )
    folds = pd.read_csv(HERE / "training.csv").set_index("size", verify_integrity=True)
    rows = []
    for fraction in SIZES:
        ids = curve(t, fraction)
        if tensor_digest(y[ids]) != folds.at[fraction, "train_hash"] or set(ids) & set(
            q
        ):
            raise ValueError("Training changed")
        pred = predict(x, t, ids, q, y[ids])
        centers = fitmeans(x, t, ids, y[ids])
        size = f"{fraction:g}"
        for m in FULL:
            for mode in ["raw", "centered"]:
                z = pred[m] if mode == "raw" else pred[m] - centers[m]
                for case in names:
                    ix = key.index[key.key.eq(case)].item()
                    np.testing.assert_allclose(
                        z[ix, idx0],
                        archive[(m, size, case, mode)],
                        atol=1e-12,
                        rtol=1e-12,
                    )
                for view, (use, axis) in tests.items():
                    block = z[:, genes.get_indexer(use)]
                    prior = initial.loc[
                        (m, size, mode, view), ["cosine", "omit_A", "omit_B", "omit_C"]
                    ].to_numpy(float)
                    for scheme, subsets in controls.items():
                        actual = responses(block, axis, subsets["observed"])[0]
                        np.testing.assert_allclose(
                            prior, actual, atol=1e-11, rtol=1e-11, equal_nan=True
                        )
                        for option, ij in subsets.items():
                            if option == "observed":
                                continue
                            null = responses(block, axis, ij)
                            for col, letter in enumerate(["none", "A", "B", "C"]):
                                rows.append(
                                    dict(
                                        method=m,
                                        size=size,
                                        mode=mode,
                                        panel=view,
                                        scheme=scheme,
                                        omit=letter,
                                        comparison=option,
                                        observed=actual[col],
                                        **counts(actual[col], null[:, col]),
                                    )
                                )
        print("finished", size, flush=True)
    frame = pd.DataFrame(rows)
    if len(frame) != len(SIZES) * len(FULL) * 2 * 2 * 2 * 3 * 4:
        raise ValueError("Comparisons")
    main = frame[frame["size"].eq("1") & frame["mode"].eq("centered")]
    gate = main.groupby("method").agg(
        tests=("passes", "size"),
        cleared=("passes", "sum"),
        worst_fraction=("fraction_worse", "min"),
        retain=("passes", "all"),
    )
    save("specificity.csv.gz", frame, write)
    save("specificity_summary.csv", gate.reset_index(), write)
    print(gate.to_string())


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("data", type=Path)
    c.add_argument("--write", action="store_true")
    a = c.parse_args()
    run(a.data, a.write)
