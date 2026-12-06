"""Forecast the external program using only the early trial and historical weights."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from endpoint import estimate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "trial_replication"))
from replicate import FORMULATION, load_design, run, update

FORMULATION_SHA = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


def main():
    config = ROOT.parent / "patient_outcomes/formulation.json"
    if hashlib.sha256(config.read_bytes()).hexdigest() != FORMULATION_SHA:
        raise ValueError("Changed ALZ unified_v17 formulation")
    anchor = json.loads((ROOT / "early_trial.json").read_text())
    history = load_design()
    if anchor["drug"].casefold() in history.index.str.casefold():
        raise ValueError("External program is present in the historical panel")
    observed, se = estimate(anchor)
    historical = history.effect.to_numpy()
    variance = historical.var(ddof=1)
    fraction = variance / (variance + se**2)
    effects = {
        "no_effect": 0.0,
        "own_trial": observed,
        "empirical": update(historical, observed, se),
        "gaussian": fraction * observed + (1 - fraction) * historical.mean(),
    }
    receipts = []
    for variant in FORMULATION["variants"]:
        pieces = []
        for omitted in history.index:
            for seed in FORMULATION["seeds"]:
                stem = (
                    ROOT.parent
                    / "trial_replication/fits"
                    / omitted.lower()
                    / f"{variant}-{seed}"
                )
                meta = json.loads(stem.with_suffix(".json").read_text())
                if meta["updates"] != FORMULATION["updates"] or set(
                    meta["training_programs"]
                ) != set(history.index) - {omitted}:
                    raise ValueError("Unexpected historical training inputs")
                draws = run(omitted, variant, seed, replay=True)
                if draws.shape != (512 * (len(history) - 1),):
                    raise ValueError("Unexpected prior sample size")
                pieces.append(draws)
                receipts.append(
                    dict(
                        omitted_program=omitted,
                        variant=variant,
                        seed=seed,
                        checkpoint_sha256=hashlib.sha256(
                            stem.with_suffix(".pt").read_bytes()
                        ).hexdigest(),
                        draws_sha256=hashlib.sha256(
                            draws.astype("<f8").tobytes()
                        ).hexdigest(),
                    )
                )
        effects[variant] = update(np.concatenate(pieces), observed, se)
    pd.Series(effects, name="forecast").rename_axis("method").to_csv(
        ROOT / "frozen.csv", float_format="%.15g"
    )
    pd.DataFrame(receipts).to_csv(ROOT / "checkpoint_receipts.csv", index=False)


if __name__ == "__main__":
    main()
