"""Compare frozen probabilities, randomized-arm changes and secondary measurements."""

import numpy as np
import pandas as pd
from clinical import collateral
from common import DESIGN, PREVIOUS, ROOT, TRIAL, adverse, write
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

BASELINES = ["prevalence", "logistic", "observed_events", "observed_changes"]


def evaluate(d, forecasts, cohort):
    complete = d.dropna(subset=["earlier", "later"]).set_index("key").sort_index()
    f = forecasts[forecasts.cohort == cohort].pivot(
        index="key", columns="method", values="risk"
    )
    if set(f.index) != set(d.dropna(subset=["earlier"]).key):
        raise ValueError("Forecast population differs from people with baseline scores")
    f = f.loc[complete.index]
    event = adverse(complete.earlier, complete.later - complete.earlier)
    losses = f.sub(event.astype(int), axis=0).pow(2)
    scores = [
        {
            "cohort": cohort,
            "method": m,
            "pairs": len(event),
            "observed_risk": event.mean(),
            "predicted_risk": f[m].mean(),
            "brier": losses[m].mean(),
            "auc": roc_auc_score(event, f[m]) if event.nunique() == 2 else np.nan,
        }
        for m in f
    ]
    rng = np.random.default_rng(47393)
    blocks = [np.flatnonzero(complete.arm.eq(a)) for a in sorted(complete.arm.unique())]
    take = np.column_stack([rng.choice(ix, size=(4000, len(ix))) for ix in blocks])
    diffs = []
    for candidate in ("primary", "primary_anchored"):
        for baseline in BASELINES:
            delta = (losses[candidate] - losses[baseline]).to_numpy()
            lo, hi = np.quantile(delta[take].mean(axis=1), [0.025, 0.975])
            diffs.append(
                {
                    "cohort": cohort,
                    "method": candidate,
                    "baseline": baseline,
                    "brier_difference": delta.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    return scores, diffs


def counts(d, cohort, rule, threshold):
    rows = []
    for arm, g in d.groupby("arm"):
        c = g.dropna(subset=["earlier", "later"])
        changes = c.later - c.earlier
        n, total = len(c), len(g)
        events = int(adverse(c.earlier, changes, rule, threshold).sum())
        lo, hi = proportion_confint(events, n, method="wilson")
        rows.append(
            {
                "cohort": cohort,
                "rule": rule,
                "threshold": threshold,
                "arm": arm,
                "enrolled": total,
                "paired": n,
                "adverse": events,
                "unknown": total - n,
                "risk": events / n,
                "low": lo,
                "high": hi,
                "mean_change": changes.mean(),
                "median_change": changes.median(),
                "min_full": events / total,
                "max_full": (events + total - n) / total,
            }
        )
    return rows


def contrast(rows):
    arm = pd.DataFrame(rows).set_index("arm")
    a, b = (arm.loc[TRIAL[key]] for key in ("active", "control"))
    low, high = confint_proportions_2indep(
        a.adverse, a.paired, b.adverse, b.paired, compare="diff", method="newcomb"
    )
    return {
        "rule": a.rule,
        "threshold": a.threshold,
        "active": a.name,
        "control": b.name,
        "paired_rd": a.risk - b.risk,
        "low": low,
        "high": high,
        "min_full_rd": a.min_full - b.max_full,
        "max_full_rd": a.max_full - b.min_full,
    }


def main():
    trial = pd.read_csv(PREVIOUS / "target_inputs.csv").merge(
        pd.read_csv(PREVIOUS / "target_outcomes.csv"), on="key", validate="one_to_one"
    )
    cohorts = {"trial": trial}
    if "retest_source" in DESIGN:
        cohorts["retest"] = pd.read_csv(ROOT / "retest_inputs.csv").merge(
            pd.read_csv(ROOT / "retest_outcomes.csv"), on="key", validate="one_to_one"
        )
    f = pd.read_csv(ROOT / "forecasts.csv")
    metrics, comparisons, arms, contrasts = [], [], [], []
    rules = [(DESIGN["rule"], t) for t in DESIGN["sensitivity"]]
    if DESIGN["rule"] == "time_reduction_percent":
        rules.append(("time_reduction_seconds", 6.8))
    for cohort, d in cohorts.items():
        scored, compared = evaluate(d, f, cohort)
        metrics.extend(scored)
        comparisons.extend(compared)
        for rule, threshold in rules:
            rows = counts(d, cohort, rule, threshold)
            arms.extend(rows)
            if cohort == "trial":
                contrasts.append(contrast(rows))
    delta = trial.later - trial.earlier
    trial["event"] = adverse(trial.earlier, delta).where(delta.notna())
    write(pd.DataFrame(metrics), "scores.csv")
    write(pd.DataFrame(comparisons), "comparisons.csv")
    write(pd.DataFrame(arms), "arms.csv")
    write(pd.DataFrame(contrasts), "contrasts.csv")
    collateral(trial, f)


if __name__ == "__main__":
    main()
