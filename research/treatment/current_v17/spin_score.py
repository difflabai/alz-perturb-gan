"""Compare frozen drug recognition rules on D-SPIN, including within-batch and donor-transfer controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import spin_observe as obs
import spin_predict as sp
import spin_train as st
from spin_screen import D, load, save

EPS = 1e-12
PAIRS = 999
DRAWS = 5000
RIVALS = st.NAMES + st.RIVALS


def win_rates(score):
    """Each row is a query. Return the win fraction for each possible true identity."""
    n = len(score)
    if n < 2 or score.shape[1] != n or score.ndim != 3 or not np.isfinite(score).all():
        raise ValueError("Expected finite square predictions")
    d = []
    for row in score:
        diff = row[:, None, :] - row[None, :, :]
        d.append(
            ((diff > EPS).sum(axis=1) + 0.5 * ((abs(diff) <= EPS).sum(axis=1) - 1))
            / (n - 1)
        )
    rates = np.stack(d)
    np.testing.assert_allclose(rates.mean(axis=1), 0.5, atol=1e-12)
    return rates


def groups(table, mode):
    if mode == "batch":
        one = table[~table.batch.str.contains("|", regex=False)]
        return [t.index.to_numpy() for _, t in one.groupby("batch") if len(t) >= 3]
    return [np.arange(len(table))]


def similarity(children, profiles, parts, panel, index, measured=None):
    cos, extra = [], []
    for space in st.SPACES:
        _names, mask = st.genes(panel, space)
        x = st.UNIT(profiles[children][:, mask])
        p = {k: v[index[children]] for k, v in parts[space].items()}
        cos.append(st.features(x, p))
        if measured is not None:
            positive = measured[space][children]
            if x.shape != positive.shape:
                raise ValueError("Wrong OP3 overlap")
            extra.append(x @ positive.T)
    ranks = st.votes(np.concatenate(cos, axis=-1))
    check = st.votes(np.stack(extra, axis=-1)) if extra else None
    return ranks, check


def scores(table, profiles, parts, panel, index, weights, mode, measured=None):
    if (
        not table.index.equals(pd.RangeIndex(len(table)))
        or table.inchikey.duplicated().any()
    ):
        raise ValueError("One row per drug required")
    n = len(table)
    methods = list(weights.index)
    if measured is not None:
        methods += ["OP3_" + k for k in st.SPACES]
    values = np.full((n, len(methods)), np.nan)
    top = np.full_like(values, np.nan)
    count = np.zeros(n, int)
    winners = np.zeros((n, 2), int)
    perm = np.zeros((PAIRS, len(methods)))
    rng = np.random.default_rng(st.SEED)
    for sel in groups(table, mode):
        if count[sel].any():
            raise ValueError("Repeated query")
        votes, control = similarity(sel, profiles, parts, panel, index, measured)
        score = votes @ weights.to_numpy().T
        if control is not None:
            score = np.concatenate((score, control), axis=-1)
        nb = len(sel)
        rates = win_rates(score)
        loc = np.arange(nb)
        values[sel] = rates[loc, loc]
        count[sel] = nb
        best = (score.max(axis=1, keepdims=True) - score) <= EPS
        top[sel] = best[loc, loc] / best.sum(axis=1)
        winners[sel, 0] = sel[np.argmax(score[:, :, methods.index(st.PRIMARY)], axis=1)]
        winners[sel, 1] = best[:, :, methods.index(st.PRIMARY)].sum(axis=1)
        if mode == "batch":
            shifts = np.array([rng.permutation(nb) for _ in range(PAIRS)])
            perm += rates[loc, shifts].sum(axis=1)
    keep = count > 0
    if not keep.any() or (mode != "batch" and not keep.all()):
        raise ValueError("Missing candidate pool")
    meta = table[keep].copy()
    meta["rivals"] = count[keep] - 1
    meta["winner_count"] = winners[keep, 1]
    meta["winner"] = [
        table.inchikey.iloc[i] if c == 1 else "" for i, c in winners[keep]
    ]
    return (
        meta,
        methods,
        values[keep],
        top[keep],
        perm / keep.sum() if mode == "batch" else None,
    )


def intervals(values, family, methods):
    _, ids = np.unique(family, return_inverse=True)
    n = int(ids.max() + 1)
    if n < 2:
        raise ValueError("Need independent families")
    counts = np.random.default_rng(st.SEED).multinomial(n, [1 / n] * n, size=DRAWS)[
        :, ids
    ]
    estimate = counts @ values / counts.sum(axis=1, keepdims=True)
    lo, hi = np.quantile(estimate, [0.025, 0.975], axis=0)
    rivals = [methods.index(k) for k in RIVALS]
    gain = estimate[:, methods.index(st.PRIMARY)] - estimate[:, rivals].max(axis=1)
    return lo, hi, np.quantile(gain, [0.025, 0.975])


def examine(
    drug, panel, weights, predictions, measured, wells, x, columns, cohort, mode
):
    keys = pd.Index(drug.inchikey)
    raw = mode if mode in obs.VARIANTS else obs.MAIN
    ix, t, y = obs.contrast(wells, x, columns, keys, raw)
    np.testing.assert_array_equal(keys[ix], t.inchikey)
    positive = None
    if mode == "overlap":
        ix = np.flatnonzero(drug.previous)
        t = t.iloc[ix].reset_index(drop=True)
        y = y[ix]
        positive = measured
    t["condition"] = mode
    for col in ["drug", "parent", "family"]:
        t[col] = drug[col].to_numpy()[ix]
    t.insert(0, "cohort", cohort)
    meta, names, rates, top, null = scores(
        t, y, predictions[cohort], panel, ix, weights, mode, positive
    )
    scores_by_parent = meta.assign(**{k: rates[:, j] for j, k in enumerate(names)})
    tops = meta.assign(**{k: top[:, j] for j, k in enumerate(names)})
    means = rates.mean(axis=0)
    lower, upper, gain = intervals(rates, meta.family, names)
    tail = (
        (1 + (null >= means - EPS).sum(axis=0)) / (PAIRS + 1)
        if null is not None
        else np.nan
    )
    stat = pd.DataFrame(
        {
            "cohort": cohort,
            "condition": mode,
            "method": names,
            "drugs": len(meta),
            "families": meta.family.nunique(),
            "batches": meta.batch.nunique() if mode == "batch" else np.nan,
            "win": means,
            "lower": lower,
            "upper": upper,
            "top_credit": top.sum(axis=0),
            "hits": (top == 1).sum(axis=0),
            "top_fraction": top.mean(axis=0),
            "chance": (1 / (1 + meta.rivals)).mean(),
            "shuffle_p": tail,
        }
    )
    best = (
        stat[stat.method.isin(RIVALS)]
        .sort_values("win", ascending=False, kind="stable")
        .iloc[0]
    )
    main = stat[stat.method.eq(st.PRIMARY)].iloc[0]
    result = {
        "cohort": cohort,
        "condition": mode,
        "drugs": len(meta),
        "families": meta.family.nunique(),
        "recognition": main.win,
        "low": main.lower,
        "high": main.upper,
        "lab_p": main.shuffle_p,
        "best": best.method,
        "best_score": best.win,
        "difference": main.win - best.win,
        "paired_low": gain[0],
        "paired_high": gain[1],
    }
    print(
        D,
        cohort,
        mode,
        len(meta),
        round(main.win, 5),
        best.method,
        round(best.win, 5),
        "tail",
        main.shuffle_p,
        flush=True,
    )
    return scores_by_parent, tops, stat, result


def run(cache, folder, check):
    params = sp.forecast(cache, folder)
    predictions = params[3]
    observations = obs.measured(folder)
    samples = []
    top = []
    table = []
    decisions = []
    for cohort in predictions:
        for mode in [*obs.VARIANTS, "batch", "overlap"]:
            rows, leaders, stats, details = examine(
                *params, *observations, cohort, mode
            )
            samples.append(rows)
            top.append(leaders)
            table.append(stats)
            decisions.append(details)
    for file, data in zip(
        ["by_drug.csv.gz", "top.csv.gz", "scores.csv", "gains.csv"],
        [samples, top, table, [pd.DataFrame(decisions)]],
        strict=True,
    ):
        save(file, pd.concat(data, ignore_index=True), check)
    compare = pd.DataFrame(decisions)
    main = compare[compare.cohort.eq(st.COHORT)].set_index("condition")
    training = load("search.csv")
    used = training.loc[
        (training["size"] == max(st.SIZES))
        & (training.step == 1200)
        & (training.search == "forced"),
        "improved",
    ]
    if len(used) != len(st.SEEDS):
        raise ValueError("Expected both attempts")
    recognized = bool(
        main.loc[obs.MAIN, "low"] > 0.5 and main.loc["batch", "lab_p"] <= 0.05
    )
    extra = bool(
        recognized
        and main.loc[obs.MAIN, "difference"] >= 0.02
        and main.loc[obs.MAIN, "paired_low"] > 0
        and main.loc["batch", "difference"] > 0
        and used.any()
        and main.loc["fifty", "difference"] > 0
    )
    save(
        "decision.json",
        {
            "reference": str(st.COHORT),
            "recognized": recognized,
            "training_improved": int(used.sum()),
            "credit_search": extra,
        },
        check,
    )
    print(D, "recognizes", recognized, "search earns credit", extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.folder, a.check)
