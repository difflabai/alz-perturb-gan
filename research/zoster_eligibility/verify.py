"""Independently check the cutoff fits and the role of local calibration and uptake."""

import argparse
import json

import numpy as np
from wales import ROOT

from model import save


def load(name):
    return json.loads((ROOT / name).read_text())


def verify():
    welsh = np.genfromtxt(ROOT / "wales.csv", delimiter=",", names=True)
    ages = welsh["weeks"]
    y = welsh["risk_percent"]
    source = load("forecasts.json")
    refs = source["methods"]
    # Direct normal equations give cutoff intercepts as linear combinations of the data.
    sensitivity = []
    for bandwidth in (104, 134.4, 156):
        levels = []
        vary = 0
        for flag in (False, True):
            ix = (abs(ages) < bandwidth) & ((ages > 0) == flag)
            x = ages[ix]
            ym = y[ix]
            weights = 1 - abs(x) / bandwidth
            A = np.c_[np.ones_like(x), x]
            coef = np.linalg.solve(A.T @ (weights[:, None] * A), A.T * weights)
            levels.append(float(coef[0] @ ym))
            vary += abs(coef[0]).sum() * 4 / (780 - 517)
        sensitivity.append(
            {
                "bandwidth_weeks": bandwidth,
                "cutoff_shift": levels[1] - levels[0],
                "max_shift_error_if_each_y_off_one_welsh_pixel": float(vary),
            }
        )
    np.testing.assert_allclose(
        sensitivity[1]["cutoff_shift"], refs["empirical"]["shift_pp"]
    )
    dig = []
    for seed in (22, 251):
        with np.load(ROOT / "weights" / f"primary-{seed}.npz") as z:
            assert z["draws"].shape == (2, 4096, 1)
            dig.append(z["draws"].mean(axis=(1, 2)) * z["scale"] + z["center"])
    np.testing.assert_allclose(
        np.mean(dig, axis=0), refs["primary_3000"]["cutoff_risks"]
    )
    en = np.genfromtxt(ROOT / "england.csv", delimiter=",", names=True)

    def simple_fits(months, risk, n):
        ix = (months >= -n) & (months < 0)
        x, y = months[ix], risk[ix]
        slope = (x - x.mean()) @ (y - y.mean()) / sum((x - x.mean()) ** 2)
        return y.mean() + slope * (np.arange(12) - x.mean())

    check = load("scores.json")
    for k in ("risk_percent", "dot_risk_percent"):
        risks = en[k]
        obs = risks[96:108]
        for n in (12, 24, 36):
            baseline = simple_fits(en["birth_month"], risks, n)
            for key, ref in refs.items():
                err = np.mean(abs(baseline + ref["shift_pp"] - obs))
                np.testing.assert_allclose(
                    err,
                    check["evaluations"][f"{k}_{n}_0"]["methods"][key]["absolute"][
                        "mae_pp"
                    ],
                )
    assert not check["advances"]
    diag = load("evidence.json")
    # Largest constant eligibility jump compatible with 20% relative efficacy
    # for cutoff compliers with baseline risk equal to the English local age trend.
    baseline = check["evaluations"]["risk_percent_24_0"]["cutoff"]
    limit = -diag["england_signed_itt_pp"]["dementia"][1]
    sites = {}
    for site, observation in diag["natural_experiments"].items():
        if site == "Wales":
            continue
        observed = -observation["policy_reduction_pp"]
        uptake_ratio = (
            observation["uptake_increase_pp"]
            / diag["natural_experiments"]["Wales"]["uptake_increase_pp"]
        )
        sites[site] = {
            "observed_pp": observed,
            "empirical_gap_pp": abs(refs["empirical"]["shift_pp"] - observed),
            "model_gap_pp": abs(refs["primary_3000"]["shift_pp"] - observed),
            "common_receipt_effect_predicted_pp": refs["empirical"]["shift_pp"]
            * uptake_ratio,
        }
    return {
        "descriptive_external_effect_comparisons": sites,
        "welsh_bandwidth": sensitivity,
        "max_gap_between_english_readings_pp": float(
            np.max(abs(en["risk_percent"] - en["dot_risk_percent"]))
        ),
        "english_control_intercept_percent": baseline,
        "upper_benefit_limit_pp": limit,
        "uptake_jump_percent_at_upper_limit_assuming_equal_baseline_risk_and_20pct_efficacy": 100
        * limit
        / (0.2 * baseline),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save("sensitivity.json", verify(), a.write)
    print(
        "Verified both digitizations, weighted cutoff regressions, trained draws and external scores"
    )
