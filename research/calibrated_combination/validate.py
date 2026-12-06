"""Freeze new-trial forecasts from three source regimens and evaluate the held-out arm."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from calibrate import COLS, METHODS, ROOT
from fit_regimen import ARMS, FORMULATION, fit
from scipy.stats import binomtest, norm

sys.path.append(str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "combination"))
from dose_retention.evaluate import mover
from forecast import rules


def read_counts(trial, arm):
    rows = (
        pd.read_csv(ROOT / trial / f"{arm}.csv")
        .set_index(["arm", "first", "second"])
        .people
    )
    idx = pd.MultiIndex.from_product([[arm], ["no", "yes"], ["no", "yes"]])
    if not rows.index.is_unique or set(rows.index) != set(idx):
        raise ValueError(f"Invalid outcome table for {trial}/{arm}")
    n = rows.reindex(idx).to_numpy()
    if n.dtype.kind not in "iu" or (n < 0).any() or not n.sum():
        raise ValueError(f"Invalid counts in {trial}/{arm}")
    return n


def masks(spec):
    valid = ~np.isin(np.arange(4), spec["unused"])
    event = np.isin(np.arange(4), spec["primary"])
    if (event & ~valid).any() or not event.any() or len(spec["states"]) != 4:
        raise ValueError("Invalid outcome mapping")
    return valid, event


def freeze(trial, spec):
    valid, event = masks(spec)
    observed = np.stack([read_counts(trial, arm) for arm in ARMS])
    if observed[:, ~valid].any():
        raise ValueError("Unexpected clinically impossible outcome")

    def smooth(x):
        p = x[:, valid] + 0.5
        return p / p.sum(axis=1, keepdims=True)

    empirical = smooth(observed)
    base = rules(empirical)
    selected = (
        pd.read_csv(ROOT / "calibration.csv")
        .query("selected")
        .set_index("rule")
        .model_weight
    )
    if set(selected.index) != set(METHODS) or not selected.index.is_unique:
        raise ValueError("Missing or repeated preselected weights")
    predictions = []
    checks = []
    draws = []

    def save(source, method, p, weight):
        full = np.zeros(4)
        full[valid] = p
        if np.any(full < 0) or not np.isclose(full.sum(), 1):
            raise ValueError("Invalid predicted distribution")
        predictions.append(
            {
                "source": source,
                "rule": method,
                "model_weight": weight,
                **dict(zip(COLS, full)),
                "primary_risk": full[event].sum(),
            }
        )

    for method, forecast in base.items():
        save("empirical", method, forecast, 0)
    for name, prob in zip(ARMS, empirical):
        save("empirical", name, prob, 0)
    save("empirical", "mean of single agents", (empirical[1] + empirical[2]) / 2, 0)
    for setting in FORMULATION["variants"]:
        modeled = []
        passed = []
        for arm, persons in zip(ARMS, observed):
            generated = np.zeros(4, dtype=int)
            for seed in FORMULATION["seeds"]:
                _, info = fit(trial, arm, setting, seed, True)
                states = np.array(info["pattern_counts"])
                if states.shape != (4,) or states.sum() != 4096 or (states < 0).any():
                    raise ValueError("Invalid replayed draws")
                generated += states
                draws.append(
                    {
                        "arm": arm,
                        "setting": setting,
                        "seed": seed,
                        **dict(zip(COLS, states)),
                    }
                )
            valid_draws = generated[valid].sum()
            rate = generated[event].sum() / valid_draws if valid_draws else np.nan
            y = persons[event].sum()
            n = persons.sum()
            lo, hi = binomtest(y, n).proportion_ci(method="wilson")
            missing = np.where((persons > 0) & (generated == 0))[0]
            ok = bool(not len(missing) and lo <= rate <= hi)
            passed.append(ok)
            modeled.append(generated)
            checks.append(
                {
                    "setting": setting,
                    "arm": arm,
                    "events": y,
                    "participants": n,
                    "observed_rate": y / n,
                    "lower95": lo,
                    "upper95": hi,
                    "model_rate": rate,
                    "invalid_draws": generated[~valid].sum(),
                    "all_draws": generated.sum(),
                    "missing_states": "|".join(map(str, missing)),
                    "passes": ok,
                }
            )
        raw = rules(smooth(np.array(modeled)))
        for method in METHODS:
            for kind, w in [
                ("raw", 1),
                ("calibrated", selected[method]),
                ("guarded", selected[method] if all(passed) else 0),
            ]:
                p = (1 - w) * base[method] + w * raw[method]
                save(f"{setting} {kind}", method, p, w)
    for name, rows in [
        ("draws", draws),
        ("source_checks", checks),
        ("frozen", predictions),
    ]:
        pd.DataFrame(rows).to_csv(
            ROOT / trial / f"{name}.csv", index=False, float_format="%.15g"
        )


def score(trial, spec):
    valid, event = masks(spec)
    table = np.stack([read_counts(trial, arm) for arm in (*ARMS, "both")])
    if table[:, ~valid].any():
        raise ValueError("Impossible recorded outcome")
    events = table[:, event].sum(axis=1)
    size = table.sum(axis=1)
    risk = events / size
    limits = np.array(
        [binomtest(y, n).proportion_ci(method="wilson") for y, n in zip(events, size)]
    )
    contrasts = []
    for name, weights in {
        "both minus first": [0, -1, 0, 1],
        "both minus second": [0, 0, -1, 1],
        "both minus neither": [-1, 0, 0, 1],
        "second minus neither": [-1, 0, 1, 0],
        "additive interaction": [1, -1, -1, 1],
    }.items():
        w = np.array(weights)
        lo, hi = mover(w, risk, limits)
        contrasts.append(
            {"contrast": name, "difference": w @ risk, "lower95": lo, "upper95": hi}
        )
    freq = table[-1, valid] / size[-1]
    predictions = pd.read_csv(ROOT / trial / "frozen.csv")
    log_losses = {}
    scores = []
    for _, row in predictions.iterrows():
        p = row[COLS].to_numpy(dtype=float)
        if (
            np.any(p < 0)
            or p[~valid].any()
            or not np.isclose(p.sum(), 1)
            or not np.isclose(row.primary_risk, p[event].sum())
        ):
            raise ValueError("Invalid frozen probabilities")
        outcome_loss = -np.log(np.maximum(1e-12, p[valid]))
        log_losses[row.source, row.rule] = outcome_loss
        scores.append(
            {
                "source": row.source,
                "rule": row.rule,
                "model_weight": row.model_weight,
                "forecast": row.primary_risk,
                "observed": risk[-1],
                "absolute_error_pp": 100 * abs(risk[-1] - row.primary_risk),
                "log_loss": freq @ outcome_loss,
            }
        )
    scores = pd.DataFrame(scores)
    results = []
    indexed = scores.set_index(["source", "rule"])
    for row in scores.loc[scores.source != "empirical"].itertuples():
        ref = indexed.loc[("empirical", row.rule)]
        delta = log_losses[row.source, row.rule] - log_losses["empirical", row.rule]
        diff = freq @ delta
        margin = norm.ppf(0.975) * np.sqrt(freq @ (delta - diff) ** 2 / (size[-1] - 1))
        results.append(
            {
                "source": row.source,
                "rule": row.rule,
                "error_change_pp": row.absolute_error_pp - ref.absolute_error_pp,
                "loss_change": diff,
                "lower95": diff - margin,
                "upper95": diff + margin,
                "beats_matched": bool(
                    row.absolute_error_pp < ref.absolute_error_pp - 1e-12
                    and diff < -1e-12
                ),
            }
        )
    for name, df in [
        ("contrasts", pd.DataFrame(contrasts)),
        ("scores", scores),
        ("matched", pd.DataFrame(results)),
    ]:
        df.to_csv(ROOT / trial / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "score"])
    args = cli.parse_args()
    design = json.loads((ROOT / "design.json").read_text())
    for trial in design["trials"]:
        (freeze if args.action == "freeze" else score)(trial, design)
