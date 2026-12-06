"""Count missed follow-up outcomes and evaluate frozen held-out probabilities."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".inputs"


def lower(success, total):
    if total == 0:
        return np.nan
    return 0.0 if success == 0 else beta.ppf(0.05, success, total - success + 1)


def additional(success, total):
    def reaches(extra):
        return lower(success + extra, total + extra) >= 0.9

    if reaches(0):
        return 0
    low, high = 0, 1
    while not reaches(high):
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if reaches(mid):
            high = mid
        else:
            low = mid
    return high


def tally(y, skip):
    event = y.eq(1)
    no_event = y.eq(0)
    missing = y.isna()
    tn, fn = int((skip & no_event).sum()), int((skip & event).sum())
    tp, fp = int((~skip & event).sum()), int((~skip & no_event).sum())
    u = int((skip & missing).sum())
    v = int((~skip & missing).sum())
    # Assign unknown skipped outcomes to events and unknown flagged outcomes to nonevents.
    se = lower(tp, tp + fn + u)
    npv = lower(tn, tn + fn + u)
    return dict(
        people=len(y),
        skipped=int(skip.sum()),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        unknown_skipped=u,
        unknown_flagged=v,
        sensitivity_lower95=lower(tp, tp + fn),
        npv_lower95=lower(tn, tn + fn),
        worst_sensitivity_lower95=se,
        worst_npv_lower95=npv,
        additional_detected_events=additional(tp, tp + fn + u),
        additional_correct_skips=additional(tn, tn + fn + u),
        qualifies=bool(skip.any() and se >= 0.9 and npv >= 0.9),
    )


def write(rows, name):
    pd.DataFrame(rows).to_csv(ROOT / name, index=False, float_format="%.10g")


def main():
    p = pd.read_csv(CACHE / "forecasts.csv", float_precision="round_trip").set_index(
        "key", verify_integrity=True
    )
    p = p.astype(float)
    digests = pd.read_csv(ROOT / "forecast_hashes.csv").set_index(
        "method", verify_integrity=True
    )
    earlier = pd.read_csv(
        CACHE / "training.csv", float_precision="round_trip"
    ).set_index("key", verify_integrity=True)
    later = pd.read_csv(CACHE / "outcomes.csv", float_precision="round_trip").set_index(
        "key", verify_integrity=True
    )
    if set(earlier.index) != set(later.index) or not earlier.fold.equals(
        later.loc[earlier.index, "fold"]
    ):
        raise ValueError("Outcome source or split changed")
    d = earlier.drop(columns="outcome").join(later[["outcome", "value", "arm"]])
    h = d.loc[d.fold.eq(1)]
    eligible = h.dropna(subset=["first", "companion"])
    if not p.index.equals(eligible.index) or set(p) != set(digests.index):
        raise ValueError("Forecast cohort or methods changed")
    for method in p:
        rep = p[[method]].to_csv(float_format="%.12f").encode()
        if (
            hashlib.sha256(rep).hexdigest() != digests.at[method, "sha256"]
            or len(p) != digests.at[method, "people"]
        ):
            raise ValueError("Forecast differs from frozen digest")
    threshold = json.loads((ROOT / "design.json").read_text())["skip_below"]
    policies = []
    for method in p:
        skip = p[method].lt(threshold).reindex(h.index, fill_value=False)
        policies.append(dict(panel="held out", method=method, **tally(h.outcome, skip)))
    complete = d[["first", "companion"]].notna().all(axis=1)
    fixed = d.flag.eq(0) & complete
    policies.append(
        dict(panel="full cohort", method="direct", **tally(d.outcome, fixed))
    )
    write(policies, "policies.csv")
    arms = []
    for arm, group in d.groupby("arm"):
        arms.append(
            dict(
                arm=arm,
                measured=int(group.outcome.notna().sum()),
                **tally(group.outcome, fixed.loc[group.index]),
            )
        )
    write(arms, "arm_counts.csv")
    scores = []
    y = h.loc[p.index, "outcome"].dropna()
    loss = p.loc[y.index].sub(y, axis=0) ** 2
    boot = np.random.default_rng(11433).integers(len(y), size=(5000, len(y)))
    for method in p:
        values = loss[method].to_numpy()
        delta = loss.primary.to_numpy() - values
        lo, hi = np.quantile(delta[boot].mean(axis=1), [0.025, 0.975])
        scores.append(
            dict(
                method=method,
                people=len(y),
                events=int(y.sum()),
                mean_probability=p.loc[y.index, method].mean(),
                brier=values.mean(),
                primary_minus_method=delta.mean(),
                difference_lower95=lo,
                difference_upper95=hi,
            )
        )
    write(scores, "scores.csv")
    result = {r["method"]: r["qualifies"] for r in policies if r["panel"] == "held out"}
    (ROOT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    by_status = []
    for panel, g in [
        ("development", d[d.fold == 0]),
        ("held out", h),
        ("full cohort", d),
    ]:
        for status, gg in g.groupby("flag", dropna=False):
            by_status.append(
                dict(
                    panel=panel,
                    early_flag=status,
                    people=len(gg),
                    later_event=int(gg.outcome.eq(1).sum()),
                    later_nonevent=int(gg.outcome.eq(0).sum()),
                    later_unknown=int(gg.outcome.isna().sum()),
                )
            )
    write(by_status, "transitions.csv")


if __name__ == "__main__":
    main()
