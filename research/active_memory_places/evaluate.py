"""Score prespecified offers at the reserved centers and estimate memory outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, VISITS, baseline, measured, reserved, table

DRAWS = 4000


def boot_counts(d):
    """Stratified resampling of people, preserving randomized arm and site sizes."""
    rng = np.random.default_rng(9367)
    counts = np.zeros((DRAWS, len(d)), dtype=np.int16)
    for idx in d.groupby(["site", "group"]).indices.values():
        n = len(idx)
        counts[:, idx] = rng.multinomial(n, np.full(n, 1 / n), DRAWS)
    return counts


def interval(draw):
    return tuple(np.quantile(draw, [0.025, 0.975]))


def held_tables(cache, write):
    held = measured(cache, reserved(cache), VISITS)
    frozen = pd.read_csv(HERE / "forecasts.csv")
    score_policy(held, frozen, "", write)


def score_policy(held, frozen, prefix, write):
    d = (
        held.merge(frozen, on=["id", "site"], validate="one_to_one")
        .sort_values("id")
        .reset_index(drop=True)
    )
    assert len(d) == len(held) == len(frozen)
    arm = d.group.eq(1).to_numpy(int)
    prop = d.assign(arm=arm).groupby("site").arm.transform("mean").to_numpy()
    offers = {
        c.removeprefix("offer_"): d[c].to_numpy()
        for c in frozen
        if c.startswith("offer_")
    }
    offers.update(all=np.ones(len(d)), none=np.zeros(len(d)))
    counts = boot_counts(d)
    values, contrasts, errors = [], [], []
    for visit in VISITS[1:]:
        obs = d[visit].notna().to_numpy()
        y = (d[visit] - d.hvltt).ge(2).to_numpy(int)
        if visit == "hvltt3":
            for c in frozen:
                if c.endswith("_0"):
                    method = c[:-2]
                    p = np.where(arm, d[method + "_1"], d[c])
                    loss = (p - y) ** 2
                    errors.append(
                        [
                            method,
                            len(y),
                            p.mean(),
                            y.mean(),
                            loss.mean(),
                            *interval(counts @ loss / len(d)),
                        ]
                    )
        for adjusted in [True, False]:
            m0 = d.logistic_0.to_numpy() if adjusted else np.zeros(len(d))
            m1 = d.logistic_1.to_numpy() if adjusted else np.zeros(len(d))
            cf0 = m0 + (1 - arm) * (y - m0) / (1 - prop)
            cf1 = m1 + arm * (y - m1) / prop
            rule_values = {
                key: cf0 + offer * (cf1 - cf0) for key, offer in offers.items()
            }
            for key, value in rule_values.items():
                take = offers[key]
                matched = (take @ arm, (1 - take) @ (1 - arm))
                values.append(
                    [
                        visit,
                        adjusted,
                        key,
                        len(d),
                        take.sum(),
                        *matched,
                        value.mean(),
                        *interval(counts @ value / len(d)),
                    ]
                )
            for key in ["low", "high", "lottery", "logistic", "all", "none"]:
                inc = rule_values["primary_3000"] - rule_values[key]
                # Missing gains can shift a policy contrast either way; vary each missing outcome separately.
                coeff = (
                    (offers["primary_3000"] - offers[key])
                    * (arm / prop - (1 - arm) / (1 - prop))
                    * (~obs)
                )
                row = [
                    visit,
                    adjusted,
                    key,
                    inc.mean(),
                    *interval(counts @ inc / len(d)),
                    inc.mean() + np.minimum(coeff, 0).mean(),
                    inc.mean() + np.maximum(coeff, 0).mean(),
                ]
                row.extend(inc[d.site == s].mean() for s in [4, 5, 6])
                contrasts.append(row)
    table(
        pd.DataFrame(
            values,
            columns=[
                "visit",
                "adjusted",
                "rule",
                "n",
                "offers",
                "selected_assigned_memory",
                "remaining_assigned_control",
                "value",
                "lower",
                "upper",
            ],
        ),
        prefix + "policy_values.csv",
        write,
    )
    table(
        pd.DataFrame(
            contrasts,
            columns=[
                "visit",
                "adjusted",
                "reference",
                "difference",
                "lower",
                "upper",
                "missing_low",
                "missing_high",
                "site4",
                "site5",
                "site6",
            ],
        ),
        prefix + "policy_contrasts.csv",
        write,
    )
    table(
        pd.DataFrame(
            errors,
            columns=["method", "n", "predicted", "observed", "brier", "lower", "upper"],
        ),
        prefix + "errors.csv",
        write,
    )


def effects(cache, write):
    d = measured(cache, baseline(cache), VISITS)
    arm_effects(d, "", write)


def arm_effects(d, prefix, write):
    summary, comparisons, strata = [], [], []
    for visit in VISITS:
        for arm, g in d.groupby("group"):
            delta = g[visit] - g.hvltt
            summary.append(
                [
                    visit,
                    arm,
                    len(g),
                    delta.notna().sum(),
                    delta.ge(2).sum(),
                    delta.mean(),
                    (g.hvltt >= 35).sum(),
                    g[visit].eq(36).sum(),
                    g[visit].eq(0).sum(),
                ]
            )
        for ref in [4, 2]:
            g = d.loc[d.group.isin([1, ref])].reset_index(drop=True)
            counts = boot_counts(g)
            weights = g.site.value_counts(normalize=True)
            results = np.zeros((DRAWS + 1, 3))
            lo, hi = 0.0, 0.0
            for (site, arm), idx in g.groupby(["site", "group"]).indices.items():
                delta = (g.loc[idx, visit] - g.loc[idx, "hvltt"]).to_numpy()
                known = np.isfinite(delta)
                gain = delta >= 2
                mat = np.vstack([np.ones(len(idx)), counts[:, idx]])
                seen = mat @ known.astype(float)
                w = weights[site] * (1 if arm == 1 else -1)
                results[:, 0] += w * (mat @ gain.astype(float)) / len(idx)
                results[:, 1] += w * seen / len(idx)
                results[:, 2] += w * (mat @ np.nan_to_num(delta)) / seen
                extra = w * (~known).mean()
                lo += min(extra, 0)
                hi += max(extra, 0)
            for i, label in enumerate(
                ["documented_gain", "coverage", "observed_change"]
            ):
                comparisons.append(
                    [
                        visit,
                        ref,
                        label,
                        results[0, i],
                        *interval(results[1:, i]),
                        results[0, i] + lo if i == 0 else np.nan,
                        results[0, i] + hi if i == 0 else np.nan,
                    ]
                )
        for level, g in d.loc[d.group.isin([1, 4])].groupby(
            pd.cut(
                d.hvltt,
                [-1, 20, 26, 32, 36],
                labels=["0-20", "21-26", "27-32", "33-36"],
            ),
            observed=True,
        ):
            for arm, a in g.groupby("group"):
                delta = a[visit] - a.hvltt
                strata.append(
                    [
                        visit,
                        str(level),
                        arm,
                        len(a),
                        delta.notna().sum(),
                        delta.ge(2).sum(),
                        delta.mean(),
                    ]
                )
    table(
        pd.DataFrame(
            summary,
            columns=[
                "visit",
                "group",
                "n",
                "observed",
                "documented_gain",
                "mean_change_observed",
                "baseline_above_34",
                "followup_ceiling",
                "followup_floor",
            ],
        ),
        prefix + "arm_outcomes.csv",
        write,
    )
    table(
        pd.DataFrame(
            comparisons,
            columns=[
                "visit",
                "comparator_group",
                "endpoint",
                "difference",
                "lower",
                "upper",
                "missing_low",
                "missing_high",
            ],
        ),
        prefix + "trial_contrasts.csv",
        write,
    )
    table(
        pd.DataFrame(
            strata,
            columns=[
                "visit",
                "baseline_hvlt",
                "group",
                "n",
                "observed",
                "documented_gain",
                "mean_change_observed",
            ],
        ),
        prefix + "entry_scores.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    held_tables(args.cache, args.write)
    effects(args.cache, args.write)
