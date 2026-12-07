"""Independently check source alignment, survival forecasts and clinical comparisons."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind_from_stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def verify():
    result = read("results")
    for source, trials in read("function").items():
        pvals = []
        adjusted = []
        for trial, weeks in trials.items():
            for week, arms in weeks.items():
                a, b = arms["semaglutide"], arms["placebo"]
                check = ttest_ind_from_stats(
                    a["mean"],
                    a["se"] * np.sqrt(a["n"]),
                    a["n"],
                    b["mean"],
                    b["se"] * np.sqrt(b["n"]),
                    b["n"],
                    equal_var=False,
                )
                saved = result["late_function"][source]["visits"][trial + "-" + week]
                np.testing.assert_allclose(saved["p"], check.pvalue)
                pvals.append(check.pvalue)
                adjusted.append(saved["holm_p"])
        np.testing.assert_allclose(multipletests(pvals, method="holm")[1], adjusted)
    registered = read("registry")
    for trial, data in registered.items():
        for arm, v in data["adl"].items():
            point = read("function")["ctad"][trial]["156"][arm]
            assert v["n"] == point["n"]
            assert abs(v["mean"] - point["mean"]) < 0.11
            assert abs(v["sd"] / np.sqrt(v["n"]) - point["se"]) < 0.07
        counts = [a["n"] for a in data["adl"].values()]
        est = result["registry_week156"]["adl"][trial]
        n_random = {"evoke": 928, "plus": 976}[trial]
        treated, control = (
            data["adl"][arm]["mean"] for arm in ["semaglutide", "placebo"]
        )
        tipped = treated - est["unobserved_treated_decrement_to_zero"]
        np.testing.assert_allclose(
            (counts[0] * treated + (n_random - counts[0]) * tipped) / n_random, control
        )
    for variant in ["primary", "challenger"]:
        curves = []
        for seed in [22, 251]:
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as state:
                # Independently recode to nearest state, including out-of-range draws.
                states = np.linspace(-1, 1, 6)
                assignments = np.abs(state["draws"] - states).argmin(axis=-1)
                curves.append(
                    [
                        np.cumsum(np.bincount(row, minlength=6))[:5] / 4096
                        for row in assignments
                    ]
                )
        rates = np.mean(curves, axis=0)
        np.testing.assert_allclose(rates, list(read("forecasts")[variant].values()))
        target = read("plus")["risk"]
        projected = np.clip(target["placebo"] + rates[0] - rates[1], 0, 1)
        np.testing.assert_allclose(
            abs(projected - target["semaglutide"]),
            result["progression"][variant + " calibrated"]["absolute_error"],
        )
    print(
        "Verified two-trial contrasts, multiplicity, registry denominators, sensitivity and model scores."
    )


if __name__ == "__main__":
    verify()
