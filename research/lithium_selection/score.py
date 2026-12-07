"""Score frozen cortical lithium distributions on separate human brain-bank cases."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp, ndtr
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
GROUPS = ("NCI", "MCI", "AD")


def read(panel):
    with (ROOT / f"{panel}.csv").open() as stream:
        return list(csv.DictReader(stream))


def values(rows, g):
    return np.array([float(r["value"]) for r in rows if r["diagnosis"] == g])


def sample_crps(sample, target):
    # E|X-y| minus half E|X-X'| for the finite empirical forecast.
    x = np.sort(sample)
    n = len(x)
    half = np.mean((2 * np.arange(n) + 1 - n) * x) / n
    return np.abs(target[:, None] - x).mean(1) - half


def evaluate():
    dev = read("development")
    external = read("external")
    groups = ("NCI", "AD")
    x = {g: np.log(values(dev, g)) for g in GROUPS}
    pool = np.concatenate(list(x.values()))
    truth = np.array([r["diagnosis"] == "AD" for r in external])
    y = np.log([float(r["value"]) for r in external])
    distributions = {"observed": [x[g] for g in groups], "pooled": [pool, pool]}
    for variant in ("primary", "challenger"):
        draws = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as a:
                np.testing.assert_allclose(
                    [a["mean"], a["sd"]], [pool.mean(), pool.std()]
                )
                draws.append(a["draws"] * a["sd"] + a["mean"])
        distributions[variant] = [np.concatenate([d[i] for d in draws]) for i in (0, 2)]
    predictions = {}
    scores = {}
    losses = {}
    for method in ("observed", "log_normal", "pooled", "primary", "challenger"):
        log_density = []
        loss = []
        for i, g in enumerate(groups):
            if method == "log_normal":
                mu, s = x[g].mean(), x[g].std()
                z = (y - mu) / s
                ll = norm.logpdf(y, mu, s)
                crps = s * (
                    z * (2 * ndtr(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)
                )
            else:
                d = distributions[method][i]
                ll = logsumexp(
                    norm.logpdf(y[:, None], d, 0.35 * pool.std()), axis=1
                ) - np.log(len(d))
                crps = sample_crps(d, y)
            log_density.append(ll)
            loss.append(crps)
        p = expit(log_density[1] - log_density[0])
        actual_loss = np.where(truth, loss[1], loss[0])
        per_person = (p - truth) ** 2
        scores[method] = {
            "balanced_brier": float(
                np.mean([per_person[truth == i].mean() for i in (0, 1)])
            ),
            "balanced_crps_log": float(
                np.mean([actual_loss[truth == i].mean() for i in (0, 1)])
            ),
            "auc": float(roc_auc_score(truth, p)),
        }
        predictions[method] = p
        losses[method] = np.column_stack([per_person, actual_loss])
    # Exploratory uncertainty on the fixed forecasts. Preserve both diagnosis
    # group sizes and pair the competing methods on the same sampled cases.
    rng = np.random.default_rng(81203)
    indices = [
        rng.choice(idx, (10000, len(idx)), replace=True)
        for idx in (np.flatnonzero(~truth), np.flatnonzero(truth))
    ]
    uncertainty = {}
    for method in ("primary", "challenger"):
        delta = losses[method] - losses["observed"]
        replicates = (
            delta[indices[0]].mean(axis=1) + delta[indices[1]].mean(axis=1)
        ) / 2
        uncertainty[method] = dict(
            zip(
                ("balanced_brier", "balanced_crps_log"),
                np.quantile(replicates, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )
    threshold = float(np.quantile(np.exp(x["NCI"]), 0.25))
    flags = {}
    for g in groups:
        d = values(external, g)
        flags[g] = {
            "n": len(d),
            "below": int(np.sum(d <= threshold)),
            "mean": float(d.mean()),
        }
    passes = [
        v
        for v in ("primary", "challenger")
        if all(
            scores[v][key] < scores[other][key]
            for other in ("observed", "pooled", "log_normal")
            for key in ("balanced_brier", "balanced_crps_log")
        )
    ]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["cell", "diagnosis", "cortex_ng_g", *predictions])
    for i, r in enumerate(external):
        w.writerow(
            [
                r["cell"],
                r["diagnosis"],
                r["value"],
                *[float(p[i]) for p in predictions.values()],
            ]
        )
    return {
        "metrics": scores,
        "paired_bootstrap_95_vs_observed": uncertainty,
        "models_passing": passes,
        "lower_quartile_cortex": threshold,
        "external": flags,
        "lower_cortex_auc": float(roc_auc_score(truth, -y)),
    }, out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results, pred = evaluate()
    for filename, content in [
        ("scores.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
        ("predictions.csv", pred),
    ]:
        path = ROOT / filename
        if args.write:
            path.write_text(content)
        else:
            assert path.read_text() == content
