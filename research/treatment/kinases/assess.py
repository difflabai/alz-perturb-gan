"""Check the immutable clinical ranks against the reserved FYN and SRC rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import average_precision_score

from kin_data import HERE, KNOWN, LIMITS, clinical_rows, signal
from predict import RULES, SEED, Fit, predict, rank, verify

PRIMARY = "mixed"
COMPARATORS = ["positive", "three", "structure", "lck", "family"]
REPS = 10000
CONC = ["vehicle", "3", "10", "30", "100", "300", "1000", "3000", "30000"]


def extract(folder, test):
    rows = []
    for row in clinical_rows(folder):
        if row[3] in LIMITS:
            assert row[25] in ("High confidence", "Low confidence")
            rows.append(
                {
                    "target": row[3],
                    "name": row[0],
                    "high": row[25] == "High confidence",
                    "eligible": row[0] in set(test.name),
                    "kd_nm": row[22],
                    "ec50_nm": row[19],
                    "se_nm": row[20],
                    "r_squared": row[23],
                    **dict(zip(CONC, row[4:13], strict=True)),
                }
            )
    df = pd.DataFrame(rows).sort_values(["target", "kd_nm"]).reset_index(drop=True)
    assert df.kd_nm.gt(0).all() and not df.duplicated(["name", "target"]).any()
    assert test.name.is_unique
    return df


def view(rows, test, target, high=True):
    data = rows[rows.target.eq(target) & (rows.high if high else True)]
    return data.set_index("name").kd_nm.reindex(test.name).to_numpy(dtype=float)


def draw_weights(clusters):
    # Sample complete connected components uniformly with replacement.
    codes, inv = np.unique(clusters, return_inverse=True)
    count = len(codes)
    draw = np.random.default_rng(SEED).multinomial(
        count, np.full(count, 1 / count), REPS
    )
    return draw[:, inv].astype(np.int32)


def weighted_ap(scores, y, weights):
    # At each distinct *positive* threshold add recall increment times precision.
    # This treats an entire block of ties as one threshold even when bootstrapped.
    totals = weights[:, y].sum(axis=1)
    accum = np.zeros(len(weights))
    for cutoff in np.unique(scores[y]):
        selected = scores >= cutoff
        higher = weights[:, selected & y].sum(axis=1)
        new = weights[:, (scores == cutoff) & y].sum(axis=1)
        accum += new * higher / np.maximum(weights[:, selected].sum(axis=1), 1)
    return accum[totals > 0] / totals[totals > 0]


def one(scores, y):
    positives = int(y.sum())
    hits = int(y[rank(scores)[:5]].sum())
    chance = hypergeom.sf(hits - 1, len(y), positives, 5)
    return {
        "positives": positives,
        "hits": hits,
        "precision5": hits / 5,
        "recall5": hits / positives if positives else np.nan,
        "ap": float(average_precision_score(y, scores)) if positives else np.nan,
        "uniform_tail": chance,
    }


def comparison(test, rows, scores, target, high, other):
    keep = (
        ~test.name.isin(KNOWN).to_numpy() if other else np.ones(len(test), dtype=bool)
    )
    observed = view(rows, test, target, high)[keep]
    y = observed <= LIMITS[target]
    eligible = np.isfinite(observed)
    truth = signal(pd.Series(observed[eligible])).to_numpy()
    meta = {
        "target": target,
        "confidence": "high" if high else "both",
        "subset": "other" if other else "all",
        "n": len(y),
        "observed": int(eligible.sum()),
    }
    cl = test.cluster.to_numpy()[keep]
    weights = draw_weights(cl)
    values = {m: scores[m].to_numpy()[keep] for m in RULES}
    res = {m: weighted_ap(x, y, weights) for m, x in values.items()}
    outputs = []
    for method, x in values.items():
        record = one(x, y)
        low, high_ci = np.nan, np.nan
        if len(res[method]):
            low, high_ci = np.quantile(res[PRIMARY] - res[method], [0.025, 0.975])
        diff = one(values[PRIMARY], y)["ap"] - record["ap"]
        pred = x[eligible]
        # The positive-neighbor comparator is a similarity, not in log affinity units.
        comparable = method != "positive"
        mae = np.mean(np.abs(pred - truth)) if comparable else np.nan
        rho = spearmanr(pred, truth).statistic if np.ptp(pred) > 0 else np.nan
        outputs.append(
            {
                **meta,
                "method": method,
                **record,
                "clusters": len(set(cl)),
                "valid": len(res[method]),
                "gain": diff,
                "gain_lower": low,
                "gain_upper": high_ci,
                "observed_mae": mae,
                "observed_rho": rho,
            }
        )
    return outputs


def selectivity(rows, test):
    result = test[["name"]].copy()
    for target in LIMITS:
        result[target] = view(rows, test, target)
    result = result.dropna(how="all").reset_index(drop=True)
    result["src_over_fyn"] = result.SRC / result.FYN
    result["separation"] = np.select(
        [
            result.src_over_fyn.ge(10),
            result.src_over_fyn.le(0.1),
            result.src_over_fyn.isna(),
        ],
        ["FYN", "SRC", "incomplete"],
        default="below tenfold",
    )
    return result.sort_values("name")


def assess(folder, write):
    fit = Fit(folder)
    predict(fit)
    rows = extract(folder, fit.test)
    summary = []
    curve = []
    for target, scores, hits in fit.run(np.arange(fit.n)):
        for high in [True, False]:
            for other in [False, True]:
                summary += comparison(fit.test, rows, scores, target, high, other)
        observed = view(rows, fit.test, target) <= LIMITS[target]
        for method in RULES:
            curve.append(
                {
                    "target": target,
                    "method": method,
                    "fraction": 1.0,
                    "n": fit.n,
                    "seed": "full",
                    "training_hits": hits,
                    **one(scores[method].to_numpy(), observed),
                }
            )
    for target, scores, hits, fraction, n, seed in fit.folds():
        y = view(rows, fit.test, target) <= LIMITS[target]
        for method in RULES:
            curve.append(
                {
                    "target": target,
                    "method": method,
                    "fraction": fraction,
                    "n": n,
                    "seed": seed,
                    "training_hits": hits,
                    **one(scores[method].to_numpy(), y),
                }
            )
    summary = pd.DataFrame(summary)
    controls = summary.query("confidence=='high' and subset=='all'").set_index("target")
    for target in LIMITS:
        group = controls.loc[target].set_index("method")
        decide = (
            group.loc[PRIMARY, "hits"] > group.loc[COMPARATORS, "hits"].max()
            and group.loc[COMPARATORS, "gain_lower"].gt(0).all()
        )
        print(target, "advance" if decide else "no advantage")
        print(
            group[
                [
                    "hits",
                    "ap",
                    "gain_lower",
                    "gain_upper",
                    "observed_mae",
                    "observed_rho",
                ]
            ]
            .round(3)
            .to_string()
        )
    verify("metrics.csv", summary, write)
    verify("learning.csv", pd.DataFrame(curve), write)
    verify("selectivity.csv", selectivity(rows, fit.test), write)
    # Keep response profiles for the hypotheses and leading compounds.
    picks = pd.read_csv(HERE / "picks.csv").filter(regex=r"^rank").to_numpy()
    names = set(picks.ravel()).union(KNOWN)
    verify("displacement.csv", rows[rows.name.isin(names)], write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assess(args.folder, args.write)
