"""Estimate the value of frozen home-level treatment policies from randomized assignments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from measure import clinical
from offer import BASE, PRIMARY, weights_at_cutoff
from wheld_data import HERE, save


def potentials(arm, y, mu0, mu1):
    # Use the trial's marginal 1:1 design. Residuals at the assigned arm only.
    return mu0 + 2 * (1 - arm) * (y - mu0), mu1 + 2 * arm * (y - mu1)


def resamples(arm):
    rng = np.random.default_rng(2147)
    return np.column_stack(
        [
            rng.choice(idx, (4000, len(idx)), replace=True)
            for idx in (np.flatnonzero(arm == 0), np.flatnonzero(arm == 1))
        ]
    )


def evaluate(cache, write):
    d, homes = clinical(cache, write)
    obs = homes[homes.block == 3].set_index("home").sort_index()
    dev = homes[homes.block != 3]
    f = pd.read_csv(HERE / "home_offers.csv")
    scores = f.pivot(index="home", columns="method", values="score").loc[obs.index]
    offers = f.pivot(index="home", columns="method", values="offer").loc[obs.index]
    arm = obs.arm.to_numpy()
    boot = resamples(arm)
    capacities = [5, 9, 14]
    paired = []
    estimates = []
    sensitivity = []
    allocation = []
    for outcome in [
        "documented",
        "gain3",
        "less_agitated",
        "both_gains",
        "q_observed",
        "stage_stable_or_better",
        "died_no_followup",
    ]:
        mu = dev.groupby("arm")[outcome].mean()
        if outcome == "documented":
            locked = (
                pd.read_csv(HERE / "development_rates.csv")
                .set_index("arm")
                .mean_home_rate
            )
            np.testing.assert_allclose(mu, locked)
        y = obs[outcome].to_numpy()
        a, b = potentials(arm, y, mu[0], mu[1])
        effect = b - a
        for k in capacities if outcome == "documented" else [9]:
            w = {m: weights_at_cutoff(scores[m], k) for m in scores}
            if k == 9:
                for m, v in w.items():
                    np.testing.assert_allclose(v, offers[m], atol=1e-10)
            for m, v in w.items():
                pred = a + v * effect
                estimates.append(
                    {
                        "outcome": outcome,
                        "slots": k,
                        "method": m,
                        "estimated_rate": pred.mean(),
                        "assigned_wheld_in_selected": v @ arm,
                        "assigned_usual_in_selected": v @ (1 - arm),
                        "offered_residents": v @ obs.residents,
                    }
                )
                if outcome == "documented" and k == 9 and m in [PRIMARY, *BASE]:
                    for active in [0, 1]:
                        for select, wt in [("selected", v), ("remaining", 1 - v)]:
                            u = wt * (arm == active)
                            allocation.append(
                                {
                                    "method": m,
                                    "assigned_arm": active,
                                    "set": select,
                                    "homes": u.sum(),
                                    "mean_home_event_rate": u @ y / u.sum()
                                    if u.sum()
                                    else np.nan,
                                }
                            )
            for m in BASE:
                diff = (w[PRIMARY] - w[m]) * effect
                lower, upper = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975])
                removed = (diff.sum() - diff) / (len(diff) - 1)
                paired.append(
                    {
                        "outcome": outcome,
                        "slots": k,
                        "comparator": m,
                        "additional": diff.mean(),
                        "lower": lower,
                        "upper": upper,
                        "min_omit_one_fixed_offers": removed.min(),
                        "max_omit_one_fixed_offers": removed.max(),
                        "slots_exchanged": np.abs(w[PRIMARY] - w[m]).sum() / 2,
                    }
                )
                if outcome == "documented" and k == 9:
                    raw0, raw1 = potentials(arm, y, 0, 0)
                    pooled = dev.documented.mean()
                    pooled0, pooled1 = potentials(arm, y, pooled, pooled)
                    sensitivity.append(
                        {
                            "comparator": m,
                            "unadjusted_ipw": np.mean(
                                (w[PRIMARY] - w[m]) * (raw1 - raw0)
                            ),
                            "resident_weighted": np.average(
                                diff, weights=obs.residents
                            ),
                            "centered_at_pooled_rate": np.mean(
                                (w[PRIMARY] - w[m]) * (pooled1 - pooled0)
                            ),
                        }
                    )
    for rows, name in [
        (paired, "policy_contrasts"),
        (estimates, "policy_values"),
        (sensitivity, "sensitivity"),
        (allocation, "assigned_counts"),
    ]:
        save(pd.DataFrame(rows), name + ".csv", write)
    predictions = pd.read_csv(HERE / "resident_forecasts.csv").set_index("id")
    test = d[d.block == 3]
    assert test.index.equals(predictions.index)
    accuracy = []
    for m in [
        "logistic",
        "real_neighbors",
        *(
            c.removesuffix("_arm0")
            for c in predictions
            if c.endswith("_arm0") and c.startswith(("primary_", "challenger_"))
        ),
    ]:
        for assigned, g in test.groupby("arm"):
            pred = predictions.loc[g.index, f"{m}_arm{assigned}"]
            accuracy.append(
                {
                    "method": m,
                    "arm": assigned,
                    "n": len(g),
                    "predicted": pred.mean(),
                    "observed": g.documented.mean(),
                    "brier": np.mean((g.documented - pred) ** 2),
                }
            )
    save(pd.DataFrame(accuracy), "assigned_arm_accuracy.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
