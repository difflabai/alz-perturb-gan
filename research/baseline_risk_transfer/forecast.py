"""Predict the treated event count using an earlier trial and a new comparator arm."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betaincinv, expit, logit
from scipy.stats import binom, qmc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from forecast_support.forecast import predict_queries


def source_draws(plan, power=11, seed=28871):
    groups = [plan[k] for k in ("source_treated", "source_control", "target_control")]
    uniforms = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power).T
    samples = []
    for (events, n), uniform in zip(groups, uniforms, strict=True):
        if not 0 < events < n:
            raise ValueError(
                "Source log odds and their observed standard error require interior counts"
            )
        samples.append(betaincinv(events + 0.5, n - events + 0.5, uniform))
    unit = np.sqrt(sum(1 / e + 1 / (n - e) for e, n in groups[:2]))
    return samples, unit


def probabilities(plan, power=11, seed=28871):
    (active, control, local), unit = source_draws(plan, power, seed)
    direction = plan["direction"]
    if direction not in (-1, 1):
        raise ValueError("Expected a benefit direction of +1 or -1")
    x = direction * (logit(active) - logit(control)) / unit
    a, n = plan["source_treated"]
    c, m = plan["source_control"]
    observed_x = direction * (logit(a / n) - logit(c / m)) / unit
    queries = pd.DataFrame(
        dict(
            key=np.arange(len(x) + 1),
            panel="new_study",
            x=np.append(x, observed_x),
            unit=unit,
        )
    )
    f = predict_queries(queries)
    forecast = f.loc[f.panel.eq("new_study")]
    p = {
        "source_risk": active,
        "risk_difference": np.clip(local + active - control, 0, 1),
        "risk_ratio": np.minimum(local * active / control, 1),
    }
    for method, rows in forecast.groupby("method", sort=False):
        rows = rows.sort_values("key")
        if list(rows.key) != list(queries.key):
            raise ValueError("Incomplete or reordered model output")
        effect = rows.audit_prediction.to_numpy()[:-1] * unit
        p[method] = expit(logit(local) + direction * effect)
    audit = forecast.loc[forecast.method.eq("primary")].sort_values("key")
    eligible = audit.eligible.to_numpy()
    support = dict(
        source_standardized_benefit=float(observed_x),
        source_se_log_odds=float(unit),
        training_min=float(audit.train_min.iloc[0]),
        training_max=float(audit.train_max.iloc[0]),
        source_in_range=bool(eligible[-1]),
        fraction_draws_in_range=float(eligible[:-1].mean()),
    )
    return p, local, support


def count_pmf(n, probabilities):
    # Integrate the binomial count over source and local-control uncertainty.
    counts = np.arange(n + 1)
    pieces = [
        binom.pmf(block[:, None], n, probabilities).mean(axis=1)
        for block in np.array_split(counts, max(1, (n + 128) // 128))
    ]
    pmf = np.concatenate(pieces)
    np.testing.assert_allclose(pmf.sum(), 1.0, atol=1e-10, rtol=0)
    return pmf / pmf.sum()


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    estimates, local, support = probabilities(plan)
    n = plan["target_treated_n"]
    records, pmfs = [], {}
    for method, p in estimates.items():
        benefit = plan["direction"] * (p - local)
        pr = count_pmf(n, p)
        low, high = np.searchsorted(np.cumsum(pr), [0.025, 0.975])
        records.append(
            dict(
                method=method,
                predicted_risk=p.mean(),
                mean_benefit_pp=100 * benefit.mean(),
                lower_count=int(low),
                upper_count=int(high),
                **{
                    f"prob_benefit_at_least_{v}pp": np.mean(benefit >= v / 100)
                    for v in (2, 5, 10)
                },
            )
        )
        pmfs[method] = pr
    pd.DataFrame(records).to_csv(
        ROOT / "forecasts.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(pmfs).rename_axis("treated_events").to_csv(
        ROOT / "count_probabilities.csv", float_format="%.12g"
    )
    (ROOT / "support.json").write_text(json.dumps(support, indent=2) + "\n")


if __name__ == "__main__":
    main()
