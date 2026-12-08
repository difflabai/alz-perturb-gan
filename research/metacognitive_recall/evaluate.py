"""Score the sealed six-month recall outcomes and both treatment-selection rules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from recall_data import HERE, PREFIXES, frame, table

FORECAST_BASES = ["persistence", "arm_mean", "regression"]
POLICY_BASES = ["random", "mistakes", "arm_mean", "regression"]
GAN = ["gan_750", "gan_1500", "gan_3000", "gan_fresh"]


def draws(arm):
    rng = np.random.default_rng(172251)
    return [
        rng.choice(np.flatnonzero(arm == a), size=(10000, (arm == a).sum()))
        for a in (0, 1)
    ]


def stats(value, simulations):
    return [value, *np.quantile(simulations, [0.025, 0.975])]


def arm_difference(outcome, arm, samples):
    return stats(
        outcome[arm == 1].mean() - outcome[arm == 0].mean(),
        outcome[samples[1]].mean(axis=1) - outcome[samples[0]].mean(axis=1),
    )


def score_forecasts(df, write):
    raw = (
        pd.read_csv(HERE / "forecasts.csv")
        .query("candidate == arm")
        .set_index("participant")
    )
    weights = pd.read_csv(HERE / "priorities.csv").set_index("participant")
    assert set(raw.index) == set(weights.index) == set(df.index)
    for method in POLICY_BASES + GAN:
        np.testing.assert_allclose(weights[method].sum(), 15)
    scored = df.dropna(subset=["six_net", "pre_net"])
    weights = weights.loc[scored.index]
    arm = scored.arm.to_numpy()
    y = scored.six_net.to_numpy()
    change = y - scored.pre_net.to_numpy()
    samples = draws(arm)
    pooled = np.hstack(samples)
    errors = {
        m: np.abs(raw.loc[scored.index, m].to_numpy() - y) for m in FORECAST_BASES + GAN
    }
    baseline = min(FORECAST_BASES, key=lambda name: errors[name].mean())
    out = []
    for m, e in errors.items():
        diff = e - errors[baseline]
        out.append(
            [
                m,
                len(e),
                *stats(e.mean(), e[pooled].mean(axis=1)),
                baseline,
                *stats(diff.mean(), diff[pooled].mean(axis=1)),
            ]
        )
    table(
        "forecast_errors",
        pd.DataFrame(
            out,
            columns=[
                "method",
                "people",
                "mae",
                "lo",
                "hi",
                "strongest_baseline",
                "difference",
                "difference_lo",
                "difference_hi",
            ],
        ),
        write,
    )
    # Uniform offers put every participant's weight at one third.
    contributions = {
        m: (weights[m].to_numpy() - 1 / 3) * change for m in POLICY_BASES + GAN
    }
    gains = {m: arm_difference(c, arm, samples) for m, c in contributions.items()}
    best = max(POLICY_BASES, key=lambda name: gains[name][0])
    rows = []
    for m, c in contributions.items():
        rows.append(
            [
                m,
                weights.loc[arm == 0, m].sum(),
                weights.loc[arm == 1, m].sum(),
                *gains[m],
                best,
                *arm_difference(c - contributions[best], arm, samples),
            ]
        )
    values = pd.DataFrame(
        rows,
        columns=[
            "method",
            "offers_observed_exercises",
            "offers_observed_coaching",
            "gain_vs_random",
            "lo",
            "hi",
            "strongest_baseline",
            "vs_baseline",
            "vs_lo",
            "vs_hi",
        ],
    )
    table("policy_values", values, write)
    p = values.set_index("method").loc["gan_3000"]
    improvement = errors[baseline].mean() - errors["gan_3000"].mean()
    table(
        "decision",
        pd.DataFrame(
            [
                {
                    "mae_gain": improvement,
                    "value_gain": p.vs_baseline,
                    "value_gain_lo": p.vs_lo,
                    "advance": improvement >= 0.5
                    and p.vs_baseline >= 0.5
                    and p.vs_lo > 0,
                }
            ]
        ),
        write,
    )


def endpoints(df, write):
    measures = [
        "net",
        "actual",
        "correct",
        "wrong",
        "submitted",
        "verbal_net",
        "visual_net",
    ]
    descriptives, effects, joint, quality = [], [], [], []
    for visit in PREFIXES:
        for metric in measures:
            key = f"{visit}_{metric}"
            sub = df.dropna(subset=[key, "pre_" + metric])
            arm = sub.arm.to_numpy()
            y = sub[key].to_numpy()
            b = sub["pre_" + metric].to_numpy()
            for a in (0, 1):
                descriptives.append(
                    [
                        visit,
                        metric,
                        a,
                        (arm == a).sum(),
                        b[arm == a].mean(),
                        y[arm == a].mean(),
                        (y - b)[arm == a].mean(),
                    ]
                )
            if visit != "pre":
                effects.append([visit, metric, *arm_difference(y - b, arm, draws(arm))])
        for task in ["visual", "verbal"]:
            prefix = f"{visit}_{task}_"
            quality.append(
                [
                    visit,
                    task,
                    int(df[prefix + "missing"].sum()),
                    int(df[prefix + "inconsistent"].sum()),
                ]
            )
        for a, group in df.groupby("arm"):
            for ceiling, g in [
                ("all", group),
                ("initial_error", group[group.pre_wrong > 0]),
                ("zero_initial_errors", group[group.pre_wrong == 0]),
            ]:
                valid = g.dropna(subset=[f"{visit}_net", "pre_net"])
                endpoint = (valid[f"{visit}_wrong"] < valid.pre_wrong) & (
                    valid[f"{visit}_correct"] >= valid.pre_correct
                )
                joint.append([visit, a, ceiling, len(g), len(valid), endpoint.sum()])
    table(
        "arm_outcomes",
        pd.DataFrame(
            descriptives,
            columns=[
                "visit",
                "measure",
                "arm",
                "observed",
                "paired_baseline",
                "at_visit",
                "change",
            ],
        ),
        write,
    )
    table(
        "contrasts",
        pd.DataFrame(
            effects,
            columns=["visit", "measure", "coaching_minus_exercises_change", "lo", "hi"],
        ),
        write,
    )
    table(
        "reliable_improvements",
        pd.DataFrame(
            joint, columns=["visit", "arm", "group", "eligible", "observed", "improved"]
        ),
        write,
    )
    table(
        "record_quality",
        pd.DataFrame(quality, columns=["visit", "task", "missing", "inconsistent"]),
        write,
    )
    d = df.dropna(subset=["six_net", "pre_net"])
    x = np.column_stack([np.ones(len(d)), d.arm, d.pre_net])
    y = d.six_net.to_numpy()
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    influence = x @ np.linalg.inv(x.T @ x)
    leverage = (influence * x).sum(axis=1)
    se = np.sqrt(((influence[:, 1] * (y - x @ coef) / (1 - leverage)) ** 2).sum())
    from scipy.stats import t

    delta = se * t.ppf(0.975, len(d) - x.shape[1])
    table(
        "adjusted_effect",
        pd.DataFrame(
            [
                {
                    "people": len(d),
                    "difference": coef[1],
                    "lo": coef[1] - delta,
                    "hi": coef[1] + delta,
                }
            ]
        ),
        write,
    )


def missing_bounds(df, write):
    rows = []
    for population in ["public", "randomized"]:
        change, score = [], []
        for a, group in df.groupby("arm"):
            n = 25 if population == "randomized" else len(group)
            absent = n - len(group)
            obs = group.dropna(subset=["six_net"])
            miss = group.loc[group.six_net.isna(), "pre_net"]
            change_sum = (obs.six_net - obs.pre_net).sum()
            change.append(
                [
                    (change_sum + (-8 - miss).sum() - 16 * absent) / n,
                    (change_sum + (8 - miss).sum() + 16 * absent) / n,
                ]
            )
            score.append(
                [
                    (obs.six_net.sum() - 8 * (n - len(obs))) / n,
                    (obs.six_net.sum() + 8 * (n - len(obs))) / n,
                ]
            )
        for k, r in [("six_month_level", score), ("change", change)]:
            rows.append([population, k, r[1][0] - r[0][1], r[1][1] - r[0][0]])
    table(
        "missing_bounds",
        pd.DataFrame(
            rows, columns=["population", "measure", "min_difference", "max_difference"]
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = frame(a.cache, list(PREFIXES))
    score_forecasts(data, a.write)
    endpoints(data, a.write)
    missing_bounds(data, a.write)
    alt = frame(a.cache, list(PREFIXES), reconstruct=True)
    checks = []
    for vis in PREFIXES:
        orig = data[vis + "_net"]
        recon = alt[vis + "_net"]
        checks.append(
            [
                vis,
                orig.notna().sum(),
                recon.notna().sum(),
                (orig.fillna(99) != recon.fillna(99)).sum(),
                recon[alt.arm == 1].mean() - recon[alt.arm == 0].mean(),
            ]
        )
    table(
        "source_sensitivity",
        pd.DataFrame(
            checks,
            columns=[
                "visit",
                "recorded_n",
                "reconstructed_n",
                "changed_scores",
                "reconstructed_arm_difference",
            ],
        ),
        a.write,
    )
