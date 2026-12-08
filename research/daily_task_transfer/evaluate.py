"""Score the committed offers against functional change in each cohort."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import HERE, irish, source, table

sys.path.insert(0, str(HERE.parent / "rivastigmine_review"))
from data import endpoint, screening


def assessments(cache):
    ir = irish(cache).set_index("id")
    d = pd.read_excel(source(cache), na_values=["Missing"]).set_index("Participant ID")
    ir["delta"] = d["ADCS-ADL Follow-up Score"] - ir.baseline_adl
    kr = screening(cache / "korea").query("mri == 2")
    kr["delta"] = endpoint(cache / "korea", kr.index)
    return {
        "Ireland": ("Ireland", ir.delta),
        "Irish program": ("Ireland", ir.loc[ir.program, "delta"]),
        "Irish Alzheimer diagnosis": (
            "Ireland",
            ir.loc[ir.diagnosis == "Alzheimers disease", "delta"],
        ),
        "Korean same-study reference": ("Korea", kr.delta),
    }


def evaluate(cache, write):
    forecasts = pd.read_csv(HERE / "forecasts.csv")
    offers, calibration, comparisons = [], [], []
    for sample, (cohort, delta) in assessments(cache).items():
        frozen = forecasts[forecasts.cohort == cohort]
        review = frozen.pivot(index="id", columns="method", values="review").loc[
            delta.index
        ]
        risk = frozen.pivot(index="id", columns="method", values="risk").loc[
            delta.index
        ]
        observed = delta.notna()
        main = "primary_3000"
        for points in (1, 3, 5):
            event = delta[observed].le(-points)
            documented = review[observed].T @ event.astype(float)
            unknown = review[~observed]
            for method in review:
                weights = unknown[main] - unknown[method]
                advantage = documented[main] - documented[method]
                offers.append(
                    {
                        "sample": sample,
                        "loss_points": points,
                        "method": method,
                        "n": len(delta),
                        "measured": len(event),
                        "cases": event.sum(),
                        "review": review[method].sum(),
                        "documented_found": documented[method],
                        "missing_review": unknown[method].sum(),
                        "primary_minus_method": advantage,
                        "primary_minus_method_min": advantage
                        + weights.clip(upper=0).sum(),
                        "primary_minus_method_max": advantage
                        + weights.clip(lower=0).sum(),
                    }
                )
        y = delta[observed].le(-3).astype(float)
        p = risk.loc[observed].dropna(axis=1, how="all")
        assert p.notna().all().all() and p.ge(0).all().all() and p.le(1).all().all()
        errors = p.sub(y, axis=0).pow(2)
        draws = np.random.default_rng(7669).integers(len(y), size=(6000, len(y)))
        for method in p:
            diff = errors[main] - errors[method]
            lo, hi = np.quantile(diff.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
            calibration.append(
                {
                    "sample": sample,
                    "method": method,
                    "assessed": len(y),
                    "cases": int(y.sum()),
                    "event_rate": y.mean(),
                    "mean_risk": p[method].mean(),
                    "brier": errors[method].mean(),
                }
            )
            comparisons.append(
                {
                    "sample": sample,
                    "method": method,
                    "assessed": len(y),
                    "primary_minus_method_brier": diff.mean(),
                    "low95": lo,
                    "high95": hi,
                }
            )
    for name, rows in [
        ("interviews", offers),
        ("calibration", calibration),
        ("paired_error", comparisons),
    ]:
        table(name + ".csv", pd.DataFrame(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
