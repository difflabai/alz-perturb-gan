"""Score frozen functional-assessment priorities on the moderate MRI group."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, endpoint, screening, selected, table

BASELINES = ["incidence", "mmse_loss", "endpoint_mmse", "logistic", "observed_density"]
PRIMARY = "primary_mixed_3000"
FRESH = "primary_mixed_fresh"


def allocate(score, k):
    s = np.asarray(score).round(8)
    edge = np.partition(s, -k)[-k]
    high = s > edge
    tie = s == edge
    return high.astype(float) + tie * (k - high.sum()) / tie.sum()


def yields(score, case, k):
    share = allocate(score, k)
    always = share == 1
    tied = (share > 0) & ~always
    left = int(k - always.sum())
    fixed = case[always].sum()
    return (
        share @ case,
        int(fixed + max(0, left - (~case[tied]).sum())),
        int(fixed + min(left, case[tied].sum())),
    )


def paired(people, forecasts):
    rng = np.random.default_rng(730311)
    case = people.adl_change.le(-3).to_numpy()
    priority = forecasts.pivot(
        index="workbook_row", columns="method", values="priority"
    ).loc[people.index]
    prob = forecasts.pivot(index="workbook_row", columns="method", values="risk").loc[
        people.index
    ]
    results = []
    for trial in range(2001):
        ix = (
            np.arange(len(case))
            if trial == 0
            else rng.integers(len(case), size=len(case))
        )
        y = case[ix]
        names = [*BASELINES, PRIMARY, FRESH]
        hit = {m: allocate(priority[m].to_numpy()[ix], 16) @ y for m in names}
        loss = {m: np.mean((prob[m].to_numpy()[ix] - y) ** 2) for m in names}
        for m in [PRIMARY, FRESH]:
            for comparator in [*BASELINES, "best_in_sample"]:
                h = (
                    max(hit[b] for b in BASELINES)
                    if comparator == "best_in_sample"
                    else hit[comparator]
                )
                b = (
                    min(loss[a] for a in BASELINES)
                    if comparator == "best_in_sample"
                    else loss[comparator]
                )
                results.append((trial, m, comparator, hit[m] - h, b - loss[m]))
    raw = pd.DataFrame(
        results,
        columns=[
            "bootstrap",
            "model",
            "comparator",
            "extra_found",
            "brier_improvement",
        ],
    )
    rows = []
    for (m, comp), g in raw.groupby(["model", "comparator"]):
        row = {"model": m, "comparator": comp}
        for name in ["extra_found", "brier_improvement"]:
            lo, hi = g.iloc[1:][name].quantile([0.025, 0.975])
            row.update(
                {name: g.iloc[0][name], name + "_lower": lo, name + "_upper": hi}
            )
        rows.append(row)
    return rows


def score(cache, write):
    patients = screening(cache)
    patients["adl_change"] = endpoint(cache, patients.index)
    patients["mmse_down3"] = patients.mmse_change <= -3
    patients["adl_loss3"] = patients.adl_change <= -3
    safety = selected(cache, ["Itch", "Rash", "Naus", "Vomi"], set(patients.index))
    assert safety.isin([0, 1]).all().all()
    patients = patients.join(safety)
    table("measured_followup.csv", patients.reset_index(), write)
    audit = []
    counts = []
    for mri, f in patients.groupby("mri"):
        for prefix, mask in [
            ("all", np.ones(len(f), bool)),
            ("mmse_down3", f.mmse_change <= -3),
            ("mmse_down1or2", f.mmse_change.between(-2, -1)),
            ("mmse_stable_or_up", f.mmse_change >= 0),
        ]:
            g = f[mask]
            counts.append(
                {
                    "mri": mri,
                    "cognition": prefix,
                    "people": len(g),
                    "adl_any_loss": g.adl_change.lt(0).sum(),
                    "adl_loss3": g.adl_loss3.sum(),
                    "adl_loss5": g.adl_change.le(-5).sum(),
                    "adl_stable_or_up": g.adl_change.ge(0).sum(),
                    "skin_flags": (g.Itch | g.Rash).sum(),
                    "gi_flags": (g.Naus | g.Vomi).sum(),
                }
            )
        for symptom, reported in {
            "Itch": [21, 13],
            "Rash": [16, 7],
            "Naus": [8, 2],
            "Vomi": [5, 1],
        }.items():
            audit.append(
                {
                    "mri": mri,
                    "workbook_flag": symptom,
                    "flagged": int(f[symptom].sum()),
                    "paper_table4": reported[mri - 1],
                }
            )
    table("cognition_and_function.csv", counts, write)
    table("adverse_events.csv", audit, write)
    held = patients.query("mri==2").copy()
    forecasts = pd.read_csv(HERE / "forecasts.csv")
    assert not forecasts.duplicated(["method", "workbook_row"]).any()
    scores = []
    allocation = []
    for name, group in forecasts.groupby("method"):
        group = group.set_index("workbook_row").sort_index()
        assert held.index.equals(group.index)
        p = group.risk.to_numpy()
        rank = group.priority.to_numpy()
        case = held.adl_loss3.to_numpy()
        w = allocate(rank, 16)
        allocation.extend(zip(held.index, np.repeat(name, len(held)), w))
        for k in [8, 16, 31]:
            for margin in [1, 3, 5]:
                y = (held.adl_change <= -margin).to_numpy()
                hits, lo, hi = yields(rank, y, k)
                scores.append(
                    {
                        "method": name,
                        "slots": k,
                        "adl_loss": margin,
                        "total_loss": y.sum(),
                        "found": hits,
                        "missed": y.sum() - hits,
                        "tie_low": lo,
                        "tie_high": hi,
                        "brier_primary": np.mean((p - case) ** 2),
                        "mean_primary_risk": p.mean(),
                    }
                )
    table(
        "allocations.csv",
        pd.DataFrame(allocation, columns=["workbook_row", "method", "share"]),
        write,
    )
    scores = pd.DataFrame(scores)
    table("scores.csv", scores, write)
    table("paired_bootstrap.csv", paired(held, forecasts), write)
    print(pd.DataFrame(counts).to_string(index=False))
    print(scores.query("slots==16 and adl_loss==3").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    score(a.cache, a.write)
