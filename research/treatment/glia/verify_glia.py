"""Check the first-repeat choices against the three other culture repeats."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score

from nominate import RULES, SEED, curves, prepare, shortlist, subsets
from plates import MINIMUM, NAMES, POS, outcome, plate_effects, verify, wells

REPS = 10000


def confirmation(level, drugs):
    responses = outcome(level)
    idx = pd.MultiIndex.from_product(
        [[2, 3, 4], drugs.index.tolist() + [POS]], names=["repeat", "code"]
    )
    obs = responses.reindex(idx)
    assert obs.plates.fillna(0).le(6).all()
    obs["passes"] = obs.margin.ge(0)
    obs["specific"] = obs.passes & obs.interaction.ge(0.3)
    obs["neurons"] = obs.rescue.ge(MINIMUM[0]) & obs.neuron_rest.ge(MINIMUM[1])
    count = obs.groupby("code")[["passes", "specific", "neurons"]].sum()
    score = count.rename(
        columns={"passes": "n_pass", "specific": "n_specific", "neurons": "n_neuron"}
    )
    score["available"] = obs.groupby("code").plates.count()
    score["confirmed"] = score.n_pass.ge(2)
    score["all_three"] = score.n_pass.eq(3)
    score["interaction"] = score.n_specific.ge(2)
    score["neurons"] = score.n_neuron.ge(2)
    typical = (
        obs.groupby("code")[NAMES + ["interaction"]].median().add_prefix("median_")
    )
    return obs, drugs[["drug", "oral_match", "status"]].join(score).join(typical)


def weights(clusters, reps=REPS):
    labels, codes = np.unique(clusters, return_inverse=True)
    n = len(labels)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=reps)
    return draws[:, codes].astype(np.int32)


def precision(y, s, w):
    """Threshold AP calculated by counting whole tied blocks at a time."""
    total = w[:, y].sum(axis=1)
    v = np.zeros(len(w))
    for th in np.unique(s[y]):
        take = s >= th
        pos = w[:, take & y].sum(axis=1)
        extra = w[:, (s == th) & y].sum(axis=1)
        v += pos * extra / np.maximum(1, w[:, take].sum(axis=1))
    return v[total > 0] / total[total > 0]


def measure(y, s):
    eligible = int(y.sum())
    ranks = np.argsort(-s, kind="stable")
    k = int(y[ranks[:5]].sum())
    return {
        "hits": k,
        "precision": k / 5,
        "recall": k / eligible if eligible else np.nan,
        "ap": average_precision_score(y, s) if eligible else np.nan,
        "uniform_tail": hypergeom.sf(k - 1, len(s), eligible, 5),
    }


def compare(forecast, out):
    results = []
    for panel, tab in subsets(forecast).items():
        assert tab.index.is_monotonic_increasing
        w = weights(tab.cluster)
        for view in ["confirmed", "all_three", "interaction", "neurons"]:
            y = out.loc[tab.index, view].to_numpy()
            all_scores = {m: tab[m].to_numpy() for m in RULES}
            boot = (
                {m: precision(y, s, w) for m, s in all_scores.items()}
                if view == "confirmed"
                else {}
            )
            for m, s in all_scores.items():
                diff = boot["mixed"] - boot[m] if boot else np.array([])
                low, high = (
                    np.quantile(diff, [0.025, 0.975]) if len(diff) else (np.nan, np.nan)
                )
                results.append(
                    {
                        "panel": panel,
                        "view": view,
                        "method": m,
                        "n": len(y),
                        "cases": int(y.sum()),
                        **measure(y, s),
                        "clusters": tab.cluster.nunique(),
                        "draws": len(diff),
                        "mix_gain_low": low,
                        "mix_gain_high": high,
                    }
                )
    return pd.DataFrame(results)


def learning(paired, data, out):
    rows = []
    for labels, tab in curves(paired, data):
        y = out.loc[tab.index, "confirmed"].to_numpy()
        for method in RULES:
            rows.append(
                {
                    "wells_per_condition": len(labels.split("-")),
                    "subset": labels,
                    "n": len(y),
                    "cases": int(y.sum()),
                    "method": method,
                    **measure(y, tab[method].to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def assess(folder, write=False):
    # Reproduce all 140 selections and the aggregate response predictions before
    # materializing any counts from repeats 2, 3 or 4.
    drugs, paired, data, forecast = prepare(folder)
    raw = wells(folder, [2, 3, 4], drugs)
    level, missing = plate_effects(raw)
    obs, out = confirmation(level, drugs)
    ctrl = obs.xs(POS, level="code")
    print("control", ctrl[["injury", "rescue", "margin"]].round(3))
    print("missing pairs", len(missing), "no pairs", obs.plates.isna().sum())
    metrics = compare(forecast, out)
    learning_table = learning(paired, data, out)
    print(
        metrics.query("panel=='all' and view=='confirmed'")[
            ["method", "cases", "hits", "ap", "mix_gain_low", "mix_gain_high"]
        ]
        .round(4)
        .to_string(index=False)
    )
    selected = shortlist(forecast).join(
        out[["available", "n_pass", "confirmed", "interaction", "neurons"]], on="code"
    )
    assert len(selected) == 140
    print("confirmed", out[out.confirmed].drug.to_list())
    print("oral", out[out.confirmed & out.oral_match.ne("")].drug.to_list())
    print("with interaction", out[out.interaction].drug.to_list())
    verify("replicates.csv", obs.reset_index(), write)
    verify("confirmation.csv", out.reset_index(), write)
    verify("metrics.csv", metrics, write)
    verify("learning.csv", learning_table, write)
    verify("selected.csv", selected, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    assess(a.folder, a.write)
