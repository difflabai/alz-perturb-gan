"""Independently check held-out errors, pooled-variance limits and ANCOVA from sufficient statistics."""

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parent


def check_ancova(target, result):
    # These orthogonal vectors realize published second moments exactly; they are algebra, not people.
    grid = np.arange(40)
    basis = np.stack([np.sin(grid * np.pi / 20), np.cos(grid * np.pi / 20)])
    basis /= basis.std(axis=1, ddof=1)[:, None]
    for key, outcome in target["china14"].items():
        x, y = [], []
        for arm in ("usual", "treat"):
            (mx, sx), (my, sy), (_, sd) = outcome[arm]
            rho = (sx**2 + sy**2 - sd**2) / (2 * sx * sy)
            x.extend(mx + sx * basis[0])
            y.extend(my + sy * (rho * basis[0] + np.sqrt(1 - rho**2) * basis[1]))
        design = np.column_stack([np.ones(80), np.repeat([0, 1], 40), x])
        beta = np.linalg.lstsq(design, y, rcond=None)[0][1]
        audited = result["china_moment_check"][key]
        assert_allclose(
            beta if key == "qol" else -beta, audited["benefit_from_moments"]
        )
        lo, hi = audited["rounding_outer_bounds"]
        assert (lo <= outcome["benefit"] <= hi) == (key != "daily_function")


def main():
    target = json.loads((ROOT / "targets.json").read_text())
    result = json.loads((ROOT / "results.json").read_text())
    forecasts = json.loads((ROOT / "forecasts.json").read_text())["forecast"]
    check_ancova(target, result)
    assert len(list((ROOT / "weights").glob("*.npz"))) == 24
    for outcome, direction in [("adas", -1), ("qol", 1)]:
        pt = target["portugal13"][outcome]
        n = np.array([28, 24])
        change = np.array(
            [pt[f"post_{a}"][0] - pt[f"pre_{a}"][0] for a in ("treat", "usual")]
        )
        difference = (change[0] - change[1]) * direction
        summary = result["portugal"][outcome]
        assert_allclose(difference, summary["benefit"])
        # Allocate the within-arm change sum of squares over a fine grid of variance shares.
        between = sum(n * (change - np.average(change, weights=n)) ** 2)
        within = 51 * pt["pooled_change_sd"] ** 2 - between
        shares = np.linspace(0.0, 1.0, 100001)
        vars_ = np.stack([shares, 1 - shares], axis=1) * within / (n - 1)
        pre_sd = np.array([pt[f"pre_{a}"][1] for a in ("treat", "usual")])
        end_sd = np.array([pt[f"post_{a}"][1] for a in ("treat", "usual")])
        usable = (
            (vars_ >= (pre_sd - end_sd) ** 2) & (vars_ <= (pre_sd + end_sd) ** 2)
        ).all(axis=1)
        se = np.sqrt((vars_[usable] / n).sum(axis=1))
        assert_allclose(
            [se.min(), se.max()],
            summary["conditional_range_of_se_given_total_change_sd"],
            atol=2e-5,
        )
        targets = np.array([target["uk26"][outcome]["benefit"], difference])
        for method, prediction in forecasts[outcome].items():
            scores = result["scores"][outcome][method]
            assert_allclose(
                abs(targets - prediction).mean(),
                scores["home_trial_mean_absolute_error"],
            )
            if targets.min() <= prediction <= targets.max():
                assert_allclose(
                    np.ptp(targets) / 2, scores["home_trial_mean_absolute_error"]
                )
    assert_allclose(
        [
            result["uk_uptake_scenarios"]["at_least_two_per_week"]["fraction"],
            result["source_cognitive_response"]["at_least_four"]["benefit"]["benefit"],
        ],
        [72 / 180, 34 / 115 - 11 / 86],
    )
    print(
        "Verified saved forecasts, trial errors, variance limits, uptake and ANCOVA reconstruction"
    )


if __name__ == "__main__":
    main()
