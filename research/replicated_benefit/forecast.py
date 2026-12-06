"""Predict the chance of a favorable confidence interval at a specified trial precision."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "trial_replication"
sys.path.append(str(ROOT.parent))
from trial_replication.replicate import FORMULATION, load_design, run

Z = norm.isf(0.025)


def thresholds():
    design = json.loads((ROOT / "design.json").read_text())
    return {
        m: (m if design["margin_units"] == "points" else -np.log1p(-m))
        for m in design["margins"]
    }


def conditioned(support, anchor):
    weights = softmax(-0.5 * ((support - anchor.effect) / anchor.se) ** 2)
    return support, weights


def distributions(drug, anchors):
    anchor = anchors.loc[drug]
    peers = anchors.drop(drug).effect.to_numpy()
    variance = peers.var(ddof=1)
    fraction = variance / (variance + anchor.se**2)
    posterior = fraction * anchor.effect + (1 - fraction) * peers.mean()
    unit = np.ones(1)
    x, w = conditioned(peers, anchor)
    result = {
        "same drug": (np.array([anchor.effect]), unit, anchor.se),
        "Gaussian": (np.array([posterior]), unit, anchor.se * np.sqrt(fraction)),
        "empirical": (x, w, 0),
        "zero": (np.zeros(1), unit, 0),
    }
    for setting in FORMULATION["variants"]:
        components = [
            conditioned(run(drug, setting, seed, True), anchor)
            for seed in FORMULATION["seeds"]
        ]
        support, weights = zip(*components)
        result[setting] = (
            np.concatenate(support),
            np.concatenate(weights) / len(weights),
            0,
        )
    return result


def exceedance(support, weights, prior_sd, trial_se, extra_sd, margin):
    total_sd = np.sqrt(prior_sd**2 + trial_se**2 + extra_sd**2)
    return weights @ ndtr((support - margin - Z * trial_se) / total_sd)


def main():
    anchors = load_design()
    designs = pd.read_csv(ROOT / "design.csv")
    if (
        designs.trial.duplicated().any()
        or not (designs.se > 0).all()
        or set(designs.drug) != set(anchors.index)
    ):
        raise ValueError("Each trial needs one positive design error and an anchor")
    margins = thresholds()
    result = []
    for drug, group in designs.groupby("drug", sort=True):
        models = distributions(drug, anchors)
        for study in group.itertuples():
            for method, (x, w, sd) in models.items():
                for strength in (0, 1):
                    for margin, target in margins.items():
                        p = exceedance(
                            x,
                            w,
                            sd,
                            study.se,
                            strength * anchors.loc[drug, "se"],
                            target,
                        )
                        result.append(
                            {
                                "drug": drug,
                                "trial": study.trial,
                                "panel": study.panel,
                                "trial_se": study.se,
                                "margin": margin,
                                "heterogeneity_in_anchor_se": strength,
                                "method": method,
                                "effect_mean": w @ x,
                                "effect_sd": np.sqrt(w @ (x - w @ x) ** 2 + sd**2),
                                "probability": p,
                            }
                        )
    pd.DataFrame(result).to_csv(
        ROOT / "predictions.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    main()
