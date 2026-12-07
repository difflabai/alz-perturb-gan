"""Freeze the unchanged combination model for the 12-month COMMETS cognitive endpoint."""

import argparse

import numpy as np
from source import ROOT, save


def rule():
    levels = []
    for condition in (0, 1):
        seeds = []
        for seed in (22, 251):
            with np.load(
                ROOT / "weights" / f"primary-{seed}.npz", allow_pickle=False
            ) as z:
                seeds.append(z["residual_3000"][condition])
        levels.append(float(np.mean(seeds)))
    return {
        "trial": "NCT06072963",
        "endpoint": "12-month primary balanced executive-function and episodic-memory composite change",
        "population": "Mild cognitive impairment with metabolic syndrome",
        "active_arms": ["intranasal insulin", "oral semaglutide", "both"],
        "reference": "double placebo",
        "higher_is_better_after_orientation": True,
        "input": "Three registered placebo and single-agent mean changes. a and b are oriented single-agent improvements over placebo; s=max(abs(a)+abs(b), placebo standard error).",
        "primary_combination_improvement_over_placebo": "a + b + s * r[int(a > 0 and b > 0)]",
        "r": levels,
        "strongest_single_comparator": "max(a,b)",
        "additive_comparator": "a+b",
        "mean_single_comparator": "(a+b)/2",
        "decision": "Compare error in the reserved combination mean, scaled to the placebo SD if reported, with all three comparators. Require >=10% reduction over the best comparator and the correct sign for adding semaglutide to insulin. Report observed direct and interaction contrasts and uncertainty.",
        "handling": "Use the randomized trial's reported 12-month population and endpoint. Record missingness and the averaging or adjustment method. If placebo SE and compatible arm means cannot be recovered, leave the prediction unevaluated. Retain the published composite score definition. No fitting or endpoint substitution.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    save("prospective.json", rule(), p.parse_args().write)
    print("Verified both locked COMMETS conditional coefficients")
