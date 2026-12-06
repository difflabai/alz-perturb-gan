"""Forecast treatment differences with source-informed and local-only beta priors."""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import betaln, expit, xlogy
from scipy.stats import binomtest, hypergeom
from train import ARMS, ENDPOINTS, FORMULATION, ROOT, model_rates

sys.path.append(str(ROOT.parent))
from dose_retention.evaluate import mover

STRENGTHS = (5, 25, 100)
SIZES = (0, 10, 25, 50, 100)


def write(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def paired_counts(data):
    data = data.set_index("arm", verify_integrity=True).loc[list(ARMS)]
    y, n = data.events.to_numpy(), data.total.to_numpy()
    if (
        y.dtype.kind not in "iu"
        or n.dtype.kind not in "iu"
        or np.any((y < 0) | (y > n) | (n <= 0))
    ):
        raise ValueError("Invalid binary outcome counts")
    return y, n


def freeze():
    source = pd.read_csv(ROOT / "source.csv")
    priors = []
    draws = []
    for endpoint in ENDPOINTS:
        y, n = paired_counts(source[source.endpoint == endpoint])
        observed = (y + 0.5) / (n + 1)
        shared = (sum(y) + 0.5) / (sum(n) + 1)
        rates = {
            "robust empirical": observed,
            "robust pooled": np.repeat(shared, 2),
            "fixed empirical": observed,
            "local only": np.repeat(0.5, 2),
        }
        for setting in FORMULATION["variants"]:
            counts = np.zeros(2, dtype=int)
            for seed in FORMULATION["seeds"]:
                prediction = model_rates(endpoint, setting, seed, True)
                values = np.array([prediction[("all", arm)] for arm in ARMS]) * 4096
                if np.any((values != np.rint(values)) | (values < 0) | (values > 4096)):
                    raise ValueError("Invalid generated count")
                counts += values.astype(int)
                for arm, value in zip(ARMS, values):
                    draws.append(
                        {
                            "endpoint": endpoint,
                            "setting": setting,
                            "seed": seed,
                            "arm": arm,
                            "positive": int(value),
                            "draws": 4096,
                        }
                    )
            rates["robust " + setting] = (counts + 0.5) / (
                4096 * len(FORMULATION["seeds"]) + 1
            )
        for method, pair in rates.items():
            priors.append(
                dict(endpoint=endpoint, method=method, **dict(zip(ARMS, pair)))
            )
    write("priors", priors)
    write("draws", draws)


def local_splits(y, n, m):
    if not 0 <= m < n:
        raise ValueError(
            "Calibration samples must leave at least one patient for scoring"
        )
    count = np.arange(max(0, m - n + y), min(m, y) + 1)
    mass = hypergeom.pmf(count, n, y, m)
    if not np.isclose(mass.sum(), 1):
        raise ValueError("Invalid sampling probabilities")
    return count, mass, (y - count) / (n - m)


def predict(method, q, c, m, count):
    weak = (count + 0.5) / (m + 1)
    if method == "local only":
        return weak, np.zeros_like(weak)
    a, b = 0.5 + c * q, 0.5 + c * (1 - q)
    strong = (a + count) / (a + b + m)
    if method == "fixed empirical":
        return strong, np.ones_like(strong)
    # Equal prior mixture weights. The binomial coefficient cancels in the odds.
    log_strong = betaln(a + count, b + m - count) - betaln(a, b)
    log_weak = betaln(0.5 + count, 0.5 + m - count) - betaln(0.5, 0.5)
    weight = expit(log_strong - log_weak)
    return weight * strong + (1 - weight) * weak, weight


def score_splits(splits, qs, c, m, method):
    residuals = []
    logs = []
    results = {}
    for arm, (count, mass, held_rate), q in zip(ARMS, splits, qs):
        estimate, weight = predict(method, q, c, m, count)
        logs.append(
            mass @ (-xlogy(held_rate, estimate) - xlogy(1 - held_rate, 1 - estimate))
        )
        residuals.append(estimate - held_rate)
        results[arm + "_prediction"] = mass @ estimate
        results[arm + "_borrow_weight"] = mass @ weight
    absolute_error = np.abs(residuals[0][:, None] - residuals[1][None, :])
    results["difference_error_pp"] = 100 * (
        splits[0][1] @ absolute_error @ splits[1][1]
    )
    results["log_loss"] = np.mean(logs)
    return results


def clinical_row(study, endpoint, y, n):
    rates = y / n
    ci = np.array(
        [binomtest(int(v), int(t)).proportion_ci(method="wilson") for v, t in zip(y, n)]
    )
    lo, hi = mover(np.array([1, -1]), rates, ci)
    return {
        "study": study,
        "endpoint": endpoint,
        "simpler_events": y[0],
        "simpler_total": n[0],
        "reference_events": y[1],
        "reference_total": n[1],
        "difference": rates[0] - rates[1],
        "lower95": lo,
        "upper95": hi,
    }


def score():
    source = pd.read_csv(ROOT / "source.csv")
    external = pd.read_csv(ROOT / "target.csv")
    priors = pd.read_csv(ROOT / "priors.csv").set_index("endpoint")
    curves = []
    clinical = []
    for endpoint, group in source.groupby("endpoint", sort=False):
        clinical.append(clinical_row("source", endpoint, *paired_counts(group)))
    for (study, endpoint), group in external.groupby(["study", "endpoint"], sort=False):
        y, n = paired_counts(group)
        clinical.append(clinical_row(study, endpoint, y, n))
        for m in SIZES:
            splits = [local_splits(h, t, m) for h, t in zip(y, n)]
            for row in priors.loc[[endpoint]].itertuples():
                for c in STRENGTHS:
                    results = score_splits(
                        splits, (row.simpler, row.reference), c, m, row.method
                    )
                    curves.append(
                        dict(
                            study=study,
                            endpoint=endpoint,
                            local_per_arm=m,
                            strength=c,
                            method=row.method,
                            **results,
                        )
                    )
    write("clinical", clinical)
    write("curves", curves)
    result = pd.DataFrame(curves)
    decision = []
    for (study, ep), g in result.query("local_per_arm==25 and strength==25").groupby(
        ["study", "endpoint"], sort=False
    ):
        rows = g.set_index("method")
        for method in ["robust primary", "robust challenger"]:
            for reference in ["robust empirical", "local only"]:
                d = (
                    rows.loc[method, ["log_loss", "difference_error_pp"]]
                    - rows.loc[reference, ["log_loss", "difference_error_pp"]]
                )
                decision.append(
                    {
                        "study": study,
                        "endpoint": ep,
                        "method": method,
                        "reference": reference,
                        "loss_change": d.log_loss,
                        "error_change_pp": d.difference_error_pp,
                        "passes": bool((d < 0).all()),
                    }
                )
    write("comparisons", decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["freeze", "score"])
    {"freeze": freeze, "score": score}[cli.parse_args().step]()
