"""Score frozen app choices and week-one review priorities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import HERE, WEEKS, design, later, read_columns, table
from scipy.stats import t

OTHER = [
    "Retained1withdraw0",
    "Post_IADL",
    "IADL_PostMinusPre",
    "Baseline_PhoneTrainingDuration_Minutes",
    "TotalTroubleshootingCalls",
    "AppUsages_CortanaorVoiceRecorder",
]


def welch(active, control):
    a, b = active.dropna(), control.dropna()
    v = np.array([a.var() / len(a), b.var() / len(b)])
    df = v.sum() ** 2 / np.sum(v**2 / np.array([len(a) - 1, len(b) - 1]))
    delta = a.mean() - b.mean()
    radius = t.ppf(0.975, df) * np.sqrt(v.sum())
    return {
        "n_reminder": len(a),
        "n_recorder": len(b),
        "reminder": a.mean(),
        "recorder": b.mean(),
        "difference": delta,
        "lower95": delta - radius,
        "upper95": delta + radius,
    }


def observations(cache, write):
    data = read_columns(cache, design(cache), [*WEEKS, *OTHER])
    data["later"] = later(data)
    data["n_late"] = data[WEEKS[1:]].count(axis=1)
    data["all_three"] = data.later.where(data.n_late.eq(3))
    data["week4_minus_week1"] = data[WEEKS[3]] - data[WEEKS[0]]
    np.testing.assert_allclose(
        data.Post_IADL - data.Pre_IADL, data.IADL_PostMinusPre, equal_nan=True
    )
    outcomes = [*WEEKS, "later", "all_three", "week4_minus_week1", *OTHER]
    contrasts = []
    for name in outcomes:
        a, b = [data.loc[data.arm.eq(arm), name] for arm in (1, 0)]
        contrasts.append({"measure": name, **welch(a, b)})
    table("trial_outcomes.csv", contrasts, write)
    table(
        "participant_outcomes.csv",
        data.reset_index()[
            [
                "person",
                "held",
                "arm",
                *WEEKS,
                "n_late",
                "later",
                "Pre_IADL",
                "Post_IADL",
                "Retained1withdraw0",
            ]
        ],
        write,
    )
    return data


def policy(held, choices, write):
    y = held.later.to_numpy()
    a = held.arm.to_numpy() == 1
    rng = np.random.default_rng(17553)
    samples = np.column_stack(
        [
            rng.choice(ix, (20000, len(ix)))
            for ix in [np.flatnonzero(~a), np.flatnonzero(a)]
        ]
    )
    rows = []
    for method, g in choices.groupby("method"):
        p = g.set_index("person").loc[held.index]
        for margin in [0, 10, 15, 20]:
            offer = p[f"offer{margin}"].to_numpy(bool)
            sign = 2 * offer * np.where(a, 1, -1)
            # Unknown assigned outcomes can range from zero to one. Contributions
            # cancel for people offered the recorder by both policies.
            low = sign * np.where(np.isfinite(y), y, ~a)
            high = sign * np.where(np.isfinite(y), y, a)
            lo, hi = np.quantile(low[samples].mean(axis=1), 0.025), np.quantile(
                high[samples].mean(axis=1), 0.975
            )
            # Separate finite-cohort bounds on causal gain: each offered
            # person has at most one observed potential outcome.
            difflo = np.where(a, np.nan_to_num(y, nan=0) - 1, -np.nan_to_num(y, nan=1))
            diffhi = np.where(a, np.nan_to_num(y, nan=1), 1 - np.nan_to_num(y, nan=0))
            rows.append(
                (
                    method,
                    margin,
                    offer.sum(),
                    (offer & a).sum(),
                    (offer & ~a).sum(),
                    (offer & ~np.isfinite(y)).sum(),
                    low.mean(),
                    high.mean(),
                    lo,
                    hi,
                    (offer * difflo).mean(),
                    (offer * diffhi).mean(),
                )
            )
    table(
        "policy.csv",
        pd.DataFrame(
            rows,
            columns=[
                "method",
                "margin_pp",
                "offers",
                "offered_reminder",
                "offered_recorder",
                "offered_missing",
                "ipw_min",
                "ipw_max",
                "bootstrap_lower",
                "bootstrap_upper",
                "cohort_causal_min",
                "cohort_causal_max",
            ],
        ),
        write,
    )


def evaluate(data, write):
    held = data[data.held]
    f = pd.read_csv(HERE / "forecasts.csv").merge(
        held[["arm", "later", "all_three"]].rename(columns={"arm": "assigned"}),
        left_on="person",
        right_index=True,
        validate="many_to_one",
    )
    factual = f[f.arm.eq(f.assigned)]
    errors = []
    for (stage, method), g in factual.groupby(["stage", "method"]):
        for target in ["later", "all_three"]:
            e = (g.estimate - g[target]).abs()
            errors.append((stage, method, target, len(e), e.count(), e.mean()))
    table(
        "errors.csv",
        pd.DataFrame(
            errors,
            columns=["stage", "method", "target", "n_forecasts", "n_observed", "mae"],
        ),
        write,
    )
    choices = pd.read_csv(HERE / "app_choices.csv")
    policy(held, choices, write)
    slots = pd.read_csv(HERE / "review_slots.csv").merge(
        held[["later", "all_three"]],
        left_on="person",
        right_index=True,
        validate="many_to_one",
    )
    reviews = []
    for method, g in slots.groupby("method"):
        for target in ["later", "all_three"]:
            low = g[target].lt(0.5)
            unknown = g[target].isna()
            assert np.isclose(g.slot.sum(), len(g) // 3)
            success = g.loc[low, "slot"].sum()
            upper = success + g.loc[unknown, "slot"].sum()
            reviews.append(
                (
                    method,
                    target,
                    len(g),
                    g.slot.sum(),
                    low.sum(),
                    unknown.sum(),
                    success,
                    upper,
                )
            )
    table(
        "review_yields.csv",
        pd.DataFrame(
            reviews,
            columns=[
                "method",
                "target",
                "eligible",
                "slots",
                "low_observed",
                "unresolved",
                "min_found",
                "max_found",
            ],
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(observations(a.cache, a.write), a.write)
