"""Evaluate held-out clinical risk, review capacity and randomized treatment allocation."""

import numpy as np
import pandas as pd
from records import GROUPED, participants
from scipy.stats import beta, norm, t
from train import ROOT


def write(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def losses(y, p):
    return {"brier": (p - y) ** 2, "log_loss": -y * np.log(p) - (1 - y) * np.log1p(-p)}


def paired_interval(delta, blocks, grouped=False):
    delta = np.asarray(delta)
    estimate = delta.mean()
    if grouped:
        groups = np.unique(blocks)
        if len(groups) < 2:
            raise ValueError("At least two validation groups required")
        deleted = np.array([delta[blocks != b].mean() for b in groups])
        se = np.sqrt(
            (len(groups) - 1) / len(groups) * ((deleted - deleted.mean()) ** 2).sum()
        )
        half = t.ppf(0.975, len(groups) - 1) * se
    else:
        half = norm.ppf(0.975) * delta.std(ddof=1) / np.sqrt(len(delta))
    return float(estimate), float(estimate - half), float(estimate + half)


def exact(count, n, tail):
    if not 0 <= count <= n or n == 0:
        raise ValueError("Invalid binomial counts")
    lo = 0 if count == 0 else beta.ppf(tail, count, n - count + 1)
    hi = 1 if count == n else beta.isf(tail, count + 1, n - count)
    return float(lo), float(hi)


def allocation(records):
    # R = control shortfall probability minus active shortfall probability.
    cells = {}
    for (high, arm), part in records.groupby(["priority", "arm"]):
        n = len(part)
        e = int(part.event.sum())
        cells[bool(high), arm] = (e / n, *exact(e, n, 0.05 / 8))
    if len(cells) != 4:
        return {"estimable": False}

    def reduction(high):
        control = cells[high, 0]
        active = cells[high, 1]
        return np.array(
            [control[0] - active[0], control[1] - active[2], control[2] - active[1]]
        )

    high = reduction(True)
    low = reduction(False)
    q = records.priority.mean()
    contrast = np.array([high[0] - low[0], high[1] - low[2], high[2] - low[1]])
    effect = q * (1 - q) * contrast
    # Compare expected shortfall under each deployment using the same stratum mix.
    all_control = q * cells[True, 0][0] + (1 - q) * cells[False, 0][0]
    all_active = q * cells[True, 1][0] + (1 - q) * cells[False, 1][0]
    targeted = all_control - q * high[0]
    random = (1 - q) * all_control + q * all_active
    if not np.isclose(random - targeted, effect[0]):
        raise ValueError("Allocation identity failed")
    return {
        "estimable": True,
        "capacity": q,
        "high_reduction": high[0],
        "low_reduction": low[0],
        "targeted_shortfall": targeted,
        "random_shortfall": random,
        "all_control_shortfall": all_control,
        "all_active_shortfall": all_active,
        "gain": effect[0],
        "lower": effect[1],
        "upper": effect[2],
    }


def evaluate():
    people = participants()
    target = people.loc[people.fold.eq(1)].set_index("key", verify_integrity=True)
    pred = pd.read_csv(ROOT / "forecasts.csv").set_index("key")
    scores = []
    diffs = []
    groups = []
    policy = []
    vectors = {}
    for method, estimate in pred.groupby("method", sort=False):
        if not estimate.index.is_unique or set(estimate.index) != set(target.index):
            raise ValueError("Validation membership differs from frozen forecasts")
        d = target.join(estimate[["probability", "priority"]], validate="one_to_one")
        if d.priority.sum() != (len(d) + 2) // 3:
            raise ValueError("Invalid referral count")
        ref = d.loc[d.arm == 0]
        if not ref.event.isin([0, 1]).all():
            raise ValueError("Invalid outcome")
        values = losses(ref.event.to_numpy(), ref.probability.to_numpy())
        vectors[method] = values
        selected = ref[ref.priority]
        scores.append(
            {
                "method": method,
                "n": len(ref),
                "events": int(ref.event.sum()),
                **{m: np.mean(v) for m, v in values.items()},
                "selected": len(selected),
                "captured": int(selected.event.sum()),
                "yield": selected.event.mean(),
                "capture_fraction": selected.event.sum() / ref.event.sum()
                if ref.event.sum()
                else np.nan,
                "mean_prediction": ref.probability.mean(),
                "observed_rate": ref.event.mean(),
            }
        )
        for (priority, arm), cell in d.groupby(["priority", "arm"]):
            groups.append(
                {
                    "method": method,
                    "priority": priority,
                    "arm": arm,
                    "n": len(cell),
                    "shortfall": int(cell.event.sum()),
                }
            )
        if not GROUPED:
            policy.append({"method": method, **allocation(d)})
    for method in ("prevalence", "kernel", "logistic"):
        for metric in ("brier", "log_loss"):
            blocks = target.loc[target.arm == 0, "block"].to_numpy()
            mean, lo, hi = paired_interval(
                vectors["primary"][metric] - vectors[method][metric], blocks, GROUPED
            )
            diffs.append(
                {
                    "reference": method,
                    "metric": metric,
                    "difference": mean,
                    "lower": lo,
                    "upper": hi,
                    "passes": hi < 0,
                }
            )
    write("scores", scores)
    write("paired_errors", diffs)
    write("priority_groups", groups)
    if policy:
        write("allocation", policy)
    perf = pd.DataFrame(scores).set_index("method")
    write(
        "selection",
        [
            {
                "all_loss_comparisons_passed": all(x["passes"] for x in diffs),
                "primary_captured": perf.loc["primary", "captured"],
                "logistic_captured": perf.loc["logistic", "captured"],
                "advance": all(x["passes"] for x in diffs)
                and perf.loc["primary", "captured"] >= perf.loc["logistic", "captured"],
            }
        ],
    )


if __name__ == "__main__":
    evaluate()
