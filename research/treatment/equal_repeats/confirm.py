"""Leave a third plate untouched. Calculate all ordered draws within a drug."""

import argparse

import numpy as np
import pandas as pd

from plates import masks
from sampling import KEY, STUDY, cuts, emit, read

REPS = 5000
SEED = 16122026


def source(z, a):
    pairs = read("plate_pairs.csv.gz").copy()
    p = read("plates.csv.gz").set_index(KEY + ["rna_plate"])
    for j in ["left", "right"]:
        choose = pd.MultiIndex.from_frame(pairs[[*KEY, j]])
        pairs[j + "_hit"] = p.direct.reindex(choose).to_numpy() > a
        pairs[j + "_project"] = p.project.reindex(choose).to_numpy()
    if pairs.left_project.isna().any() or pairs.right_project.isna().any():
        raise ValueError("No pairing info")
    df = pairs.merge(z[[*KEY, "positive", "n"]], on=KEY, validate="m:1")
    df["both"] = df.left_hit & df.right_hit
    df["mix"] = df.direct.gt(a)
    df["mix_neither"] = df["mix"] & ~(df.left_hit | df.right_hit)
    df["mix_both"] = df["mix"] & df.both
    df["mix_one"] = df["mix"] & (df.left_hit ^ df.right_hit)
    other = df.positive - df.left_hit.astype(int) - df.right_hit.astype(int)
    if (
        not (df.both == df.direct_both).all()
        or (other < 0).any()
        or (other > df.n - 2).any()
    ):
        raise ValueError("Counts disagree")
    eligible = df.n.ge(3)
    df["third"] = other / (df.n - 2).where(eligible)
    df["codes"] = df.left_project.ne(df.right_project)
    df["any_hit"] = df.left_hit | df.right_hit
    df["single"] = (df.left_hit.astype(int) + df.right_hit.astype(int)) / 2
    for marker in ["both", "mix", "mix_neither", "mix_one", "mix_both", "single"]:
        df[marker + "_then"] = df[marker] * df.third
    return df


def upper(x):
    return np.divide(x[:, 1], x[:, 0], out=np.full(len(x), np.nan), where=x[:, 0] > 0)


def contrast(x, cols, ref=None):
    # Aggregate over levels, then give each drug one vote. A family travels
    # together on every draw, here and in the matched project comparison.
    def blank():
        return {
            k: np.nan
            for k in [
                "success",
                "base",
                "rate",
                "low",
                "high",
                "delta",
                "delta_low",
                "delta_high",
                "valid",
                "contrast_valid",
            ]
        }

    if not len(x):
        return blank()
    values = x.groupby(["family", "key"])[
        list(cols) + (list(ref) if ref else [])
    ].mean()
    if values.isna().any().any():
        raise ValueError("Incomplete rates")
    a = values.groupby(level=0).sum().to_numpy()
    ids = len(a)
    family = np.random.default_rng(SEED).multinomial(
        ids, np.full(ids, 1 / ids), size=REPS
    )
    y = np.vstack([a.sum(axis=0), family @ a])
    rates = upper(y[:, :2])

    def stats(z):
        valid = z[1:][np.isfinite(z[1:])]
        if len(valid) == 0:
            return (np.nan, np.nan, 0)
        return (*np.quantile(valid, [0.025, 0.975]), len(valid))

    result = blank()
    result.update(base=y[0, 0], success=y[0, 1], rate=rates[0])
    result["low"], result["high"], result["valid"] = stats(rates)
    if ref:
        delta = rates - upper(y[:, 2:])
        result["delta"] = delta[0]
        result["delta_low"], result["delta_high"], result["contrast_valid"] = stats(
            delta
        )
    return result


def evidence(z):
    df = source(z, cuts()["direct"])
    types = ["mix", "both", "mix_neither", "mix_one", "mix_both", "single"]
    cols = [c for label in types for c in [label, label + "_then"]]
    rates = df[df.n.ge(3)].groupby(KEY)[cols].mean().reset_index()
    rates = z.merge(rates, on=KEY, how="left", validate="1:1", suffixes=("_plate", ""))
    if not np.allclose(rates[rates.n.ge(3)].both, rates[rates.n.ge(3)].two, atol=1e-12):
        raise ValueError("Pair probabilities disagree")
    results = []
    for scope, mask in masks(z).items():
        if scope not in ["common", "near 1", "lower", "within", "within missing"]:
            continue
        selected = rates[mask & rates.repeat]

        def add(label, g, x, y=None, scope=scope):
            record = {
                "scope": scope,
                "rule": label,
                "levels": len(g),
                "drugs": g.key.nunique(),
                "families": g.family.nunique(),
                "levels_with_hit": g[x[0]].gt(0).sum(),
                "drugs_with_hit": g.loc[g[x[0]].gt(0), "key"].nunique(),
                "drugs_repeated": g.loc[g[x[1]].gt(0), "key"].nunique(),
            }
            info = contrast(g, x, y)
            results.append(dict(**record, **info))

        usual = ["one", "two"]
        add("one then another", selected, usual)
        cross = selected[selected.projects.ge(2)]
        add("same panel", cross, usual)
        add("different projects", cross, ["project_hit", "project_pair"], usual)
        valid = selected[selected.control_complete]
        add("full controls", valid, usual)
        add("after correction", valid, ["adj_one", "adj_two"], usual)
        v = selected[selected.n.ge(3)]
        for label in types:
            add(
                label,
                v,
                [label, label + "_then"],
                ["mix", "mix_then"] if label in ["both", "single"] else None,
            )
    return rates.loc[
        rates.n.ge(3),
        [
            "key",
            "name",
            "family",
            "pert_dose",
            "n",
            "growth",
            "within",
            "common",
            *cols,
        ],
    ], pd.DataFrame(results)


def run(check):
    z = read("levels.csv.gz")
    stories, stats = evidence(z)
    emit("third_plate.csv.gz", stories, check)
    emit("confirmation.csv", stats, check)
    print(STUDY, len(stories), stats[stats.scope.eq("common")].rate.round(3).to_list())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    run(not parser.parse_args().write)
