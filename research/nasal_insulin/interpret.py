"""Recover the safety, attrition, long-term outcome and dose-order checks."""

import argparse
import json
import math
from itertools import product

import numpy as np
from forecast import design
from source import ROOT, endpoints, save, study


def validate_missing(available, reserved, trial):
    flow = trial["resultsSection"]["participantFlowModule"]["periods"][0]["milestones"]
    assigned = {v["groupId"]: int(v["numSubjects"]) for v in flow[0]["achievements"]}
    assert flow[0]["type"] == "STARTED" and assigned["FG002"] == 11
    full = assigned["FG000"]
    out = {}
    for name, visits in available.items():
        insulin = visits["arms"]["insulin"]
        both = reserved[name]["arms"]["both"]
        assert both["n"] == assigned["FG002"]
        count = full - insulin["n"]

        diffs = [-0.1, 0, 0.1] if name == "PACC5" else [-1.0, 0.0, 1.0]
        out[name] = {
            "insulin_missing": count,
            "randomized_insulin": full,
            "missing_insulin_mean_for_both_minus_insulin": {
                str(v): (full * (both["mean"] - v) - insulin["n"] * insulin["mean"])
                / count
                for v in diffs
            },
        }
    return out


def crossover(trial):
    measures = endpoints(trial)[:2]
    out = {}
    for k, m in zip(("csf_insulin", "recall"), measures, strict=True):
        counts = [int(v["value"]) for v in m["denoms"][0]["counts"]]
        assert counts == [1, 4, 3, 2, 0, 0] and [c["title"] for c in m["classes"]] == [
            "20 IU Insulin",
            "40 IU Insulin",
        ]
        vals = []
        for c in m["classes"]:
            cells = c["categories"][0]["measurements"]
            assert [v["groupId"] for v in cells] == [f"OG00{j}" for j in range(4)]
            vals.append(np.array([float(v["value"]) for v in cells]))
        out[k] = {}
        for j, device in [(0, "CPS"), (2, "VP7")]:
            assert all(device in m["groups"][i]["title"] for i in (j, j + 1))
            d = (vals[1] - vals[0])[j : j + 2]
            out[k][device] = {
                "n_by_sequence": counts[j : j + 2],
                "dose_40_minus_20_by_sequence": d.tolist(),
                "participant_weighted": float(np.average(d, weights=counts[j : j + 2])),
                "equal_sequence_weight": float(np.mean(d)),
                "period_2_minus_1_additive_model": float((d[0] - d[1]) / 2),
            }
            if device == "CPS":
                out[k][device][
                    "missing_three_mean_difference_for_zero_full_contrast"
                ] = float(-np.dot(d, counts[:2]) / 3)
    return out


def estimate_gap(available, reserved, forecasts):
    # Exact extrema for the two fixed forecasts over rounded target mean and scoring SD.
    bounds = []
    for key, rec in available.items():
        obs = reserved[key]["arms"]["both"]["mean"]
        sd = rec["arms"]["placebo"]["sd"]
        primary, single = (forecasts[key][k] for k in ("primary_3000", "best_single"))
        ys = [
            obs - 0.05,
            obs + 0.05,
            *[v for v in (primary, single) if obs - 0.05 <= v <= obs + 0.05],
        ]
        values = [
            (abs(primary - y) - abs(single - y)) / s
            for y, s in product(ys, (sd - 0.05, sd + 0.05))
        ]
        bounds.append([min(values), max(values)])
    return np.mean(bounds, axis=0).tolist()


def check(cache):
    target = study("NCT05081219", cache)
    a = json.loads((ROOT / "available.json").read_text())
    b = json.loads((ROOT / "reserved.json").read_text())
    f = json.loads((ROOT / "forecasts.json").read_text())
    serious = endpoints(target)[0]
    outcomes = serious["classes"][0]["categories"][0]["measurements"]
    assert all(int(i["value"]) == 0 for i in outcomes) and "Serious" in serious["title"]
    n = sum(int(v["value"]) for v in serious["denoms"][0]["counts"])
    n_combo = next(
        int(v["value"])
        for v in serious["denoms"][0]["counts"]
        if v["groupId"] == "OG002"
    )
    registry12 = {}
    for key, m in zip(
        ("ADAS12", "memory", "ADL_MCI", "CDR_SB"),
        endpoints(study("NCT01767909", cache))[:4],
        strict=True,
    ):
        first = m["classes"][0]
        assert (
            "Blinded Phase (M12" in first["title"]
            and m["dispersionType"] == "Standard Error"
        )
        vals = first["categories"][0]["measurements"]
        registry12[key] = [float(v["value"]) for v in vals]
    # Published 12-month randomized contrasts and 95% CIs in independent sequential device cohorts.
    d1, d2 = (-2.81, -6.09, 0.45), (0.0258, -1.771, 1.822)
    half = math.hypot((d1[2] - d1[1]) / 2, (d2[2] - d2[1]) / 2)
    dif = d1[0] - d2[0]
    _, source_residuals, groups = design(
        json.loads((ROOT / "development.json").read_text())
    )
    source_means = [float(np.mean(source_residuals[groups == g])) for g in (0, 1)]
    learned = {}
    for step in (750, 1500, 3000):
        per_seed = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"primary-{seed}.npz") as archive:
                per_seed.append(archive[f"residual_{step}"])
        learned[step] = np.mean(per_seed, axis=0).tolist()
    return {
        "source_conditional_residual_means": source_means,
        "learned_primary_conditional_residual_means": learned,
        "participant_missingness": validate_missing(a, b, target),
        "fixed_forecast_error_gap_rounding": estimate_gap(a, b, f),
        "four_week_serious_related": {
            "events": 0,
            "evaluated": n,
            "combination_evaluated": n_combo,
            "combination_one_sided_95_upper": 1 - 0.05 ** (1 / n_combo),
            "one_sided_exact_95_upper": 1 - 0.05 ** (1 / n),
        },
        "sniff_device2_12_month_means_insulin_placebo": registry12,
        "sniff_difference_of_device_contrasts": {
            "estimate": dif,
            "approx_ci": [dif - half, dif + half],
        },
        "acute_crossover": crossover(study("NCT04199767", cache)),
    }


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    save("interpretation.json", check(args.cache), args.write)
    print(
        "Verified cognitive attrition, serious adverse events, independent delivery and longer-term results"
    )
