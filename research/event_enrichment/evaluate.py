"""Freeze source-only and comparator-anchored estimates, then score the target."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from train import ARMS, FORMULATION, ROOT, SCOPES, WEIGHTS, fit


def counts(filename, arms):
    table = pd.read_csv(ROOT / filename).set_index("arm")
    if not table.index.is_unique or set(table.index) != set(arms):
        raise ValueError(f"Unexpected arms in {filename}")
    values = table.loc[list(arms), ["events", "total"]].to_numpy()
    events, total = values.T
    if values.dtype.kind not in "iu" or np.any(
        (events < 0) | (events > total) | (total < 2)
    ):
        raise ValueError(f"Invalid trial counts in {filename}")
    return events, total


def save(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def odds(p):
    return p / (1 - p)


def inv_odds(o):
    return o / (1 + o)


def freeze():
    y, n = counts("source.csv", ARMS)
    smooth = (y + 0.5) / (n + 1)
    forecasts = []

    def add(method, risks, source_odds_ratio):
        a, c = risks
        forecasts.append(
            {
                "method": method,
                "active": a,
                "control": c,
                "difference": a - c,
                "odds_ratio": source_odds_ratio,
            }
        )

    empirical_or = odds(smooth[0]) / odds(smooth[1])
    add("observed arms", y / n, empirical_or)
    add("smoothed arms", smooth, empirical_or)
    add("common risk", [sum(y) / sum(n)] * 2, 1.0)
    draws, source_fit = [], []
    for mode, weight in WEIGHTS.items():
        for variant in FORMULATION["variants"]:
            for scope in SCOPES:
                for seed in FORMULATION["seeds"]:
                    rates = fit(mode, scope, variant, seed, True)
                    for (_, arm), risk in rates.items():
                        positive = round(risk * 4096)
                        if not 0 <= positive <= 4096 or positive != risk * 4096:
                            raise ValueError("Expected positive count from 4,096 draws")
                        draws.append(
                            {
                                "mode": mode,
                                "variant": variant,
                                "scope": scope,
                                "seed": seed,
                                "arm": arm,
                                "positive": positive,
                                "draws": 4096,
                            }
                        )
            selected = pd.DataFrame(draws).query("mode==@mode and variant==@variant")
            for approach in ["separate", "joint"]:
                by_arm = (
                    selected[selected.scope == "joint"]
                    if approach == "joint"
                    else selected[selected.scope != "joint"]
                )
                sums = (
                    by_arm.groupby("arm")[["positive", "draws"]].sum().loc[list(ARMS)]
                )
                if not (sums.draws == 8192).all():
                    raise ValueError("Incomplete seed or arm")
                corrected = inv_odds(
                    (sums.positive + 0.5) / (sums.draws - sums.positive + 0.5) / weight
                ).to_numpy()
                name = f"{approach} {mode} {variant}"
                add(name, corrected, odds(corrected[0]) / odds(corrected[1]))
                for i, arm in enumerate(ARMS):
                    source_fit.append(
                        {
                            "method": name,
                            "arm": arm,
                            "people": n[i],
                            "events": y[i],
                            "observed": y[i] / n[i],
                            "training_rate": weight
                            * y[i]
                            / (n[i] - y[i] + weight * y[i]),
                            "generated_positive": sums.positive.iloc[i],
                            "generated_total": sums.draws.iloc[i],
                            "corrected_rate": corrected[i],
                        }
                    )
    save("draws", draws)
    save("source_fit", source_fit)
    save("frozen", forecasts)


def anchor():
    y, n = counts("target_control.csv", ["control"])
    c = float(((y + 0.5) / (n + 1))[0])
    source = pd.read_csv(ROOT / "frozen.csv").set_index("method")
    s = source.loc["smoothed arms"]
    out = [
        {"method": row.Index, "forecast": inv_odds(odds(c) * row.odds_ratio)}
        for row in source.itertuples()
    ]
    out.extend(
        [
            {"method": "local no effect", "forecast": c},
            {
                "method": "observed risk difference",
                "forecast": np.clip(
                    c + source.loc["observed arms", "difference"], 0, 1
                ),
            },
            {
                "method": "observed relative risk",
                "forecast": np.clip(c * s.active / s.control, 0, 1),
            },
        ]
    )
    save("anchored", out)


def losses(prob):
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    return -np.log(p), -np.log1p(-p)


def contrast(rows, source_events, source_total, trial):
    y, n = source_events, source_total
    risk = y / n
    bounds = np.array(
        [
            binomtest(int(e), int(total)).proportion_ci(method="wilson")
            for e, total in zip(y, n)
        ]
    )
    a, c = risk
    rows.append(
        {
            "trial": trial,
            "active_events": y[0],
            "active_total": n[0],
            "control_events": y[1],
            "control_total": n[1],
            "difference": a - c,
            "lower95": a - c - np.hypot(a - bounds[0, 0], bounds[1, 1] - c),
            "upper95": a - c + np.hypot(bounds[0, 1] - a, c - bounds[1, 0]),
        }
    )


def score():
    source_y, source_n = counts("source.csv", ARMS)
    ay, an = counts("target_active.csv", ["active"])
    cy, cn = counts("target_control.csv", ["control"])
    y, n = np.r_[ay, cy], np.r_[an, cn]
    risk = y / n
    effects = []
    contrast(effects, source_y, source_n, "source")
    contrast(effects, y, n, "target")
    save("clinical_effects", effects)
    source = pd.read_csv(ROOT / "frozen.csv").set_index("method")
    dev = {}
    scores = []
    for row in source.itertuples():
        pos, neg = losses(np.array([row.active, row.control]))
        dev[row.Index] = (pos, neg)
        scores.append(
            {
                "method": row.Index,
                "active": row.active,
                "control": row.control,
                "predicted_difference": row.difference,
                "observed_difference": risk[0] - risk[1],
                "difference_error_pp": 100 * abs(row.difference - risk[0] + risk[1]),
                "log_loss": (risk * pos + (1 - risk) * neg).mean(),
            }
        )
    save("scores", scores)
    summary = pd.DataFrame(scores).set_index("method")
    comparisons = []
    for method in source.index:
        if " enriched " not in method:
            continue
        for ref in ["observed arms", method.replace(" enriched ", " natural ")]:
            dp, dn = np.array(dev[method]) - np.array(dev[ref])
            delta = (risk * dp + (1 - risk) * dn).mean()
            se = 0.5 * np.sqrt(np.sum((dp - dn) ** 2 * risk * (1 - risk) / (n - 1)))
            width = norm.ppf(0.975) * se
            err = (
                summary.loc[method, "difference_error_pp"]
                - summary.loc[ref, "difference_error_pp"]
            )
            comparisons.append(
                {
                    "method": method,
                    "reference": ref,
                    "error_change_pp": err,
                    "loss_change": delta,
                    "lower95": delta - width,
                    "upper95": delta + width,
                    "passes": (err < 0 and delta + width < 0),
                }
            )
    save("comparisons", comparisons)
    forecasts = pd.read_csv(ROOT / "anchored.csv")
    pos, neg = losses(forecasts.forecast)
    forecasts["observed_active"] = risk[0]
    forecasts["active_error_pp"] = 100 * abs(forecasts.forecast - risk[0])
    forecasts["active_log_loss"] = risk[0] * pos + (1 - risk[0]) * neg
    save("anchored_scores", forecasts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["freeze", "anchor", "score"])
    {"freeze": freeze, "anchor": anchor, "score": score}[cli.parse_args().stage]()
