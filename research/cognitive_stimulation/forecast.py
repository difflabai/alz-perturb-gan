"""Combine the archived source fits and direct comparators before target scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def store(name, obj, write):
    path = ROOT / name
    serialized = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if write:
        path.write_text(serialized)
    elif path.read_text() != serialized:
        raise ValueError(f"Replay differs at {name}")


def predictions():
    raw = (ROOT / "source.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    source = json.loads(raw)
    predictions = {}
    calibration = {}
    for outcome, summary in source["outcomes"].items():
        forecasts = {
            "adjusted group effect": summary["adjusted"],
            "group change difference": summary["change_mean"][1]
            - summary["change_mean"][0],
            "half adjusted group effect": summary["adjusted"] / 2,
            "zero": 0.0,
        }
        diagnostics = {}
        for variant in ("primary", "challenger"):
            for method in ("conditional", "separate"):
                samples = []
                for seed in (22, 251):
                    by_arm = {}
                    for design in (
                        ("conditional",)
                        if method == "conditional"
                        else ("usual", "group")
                    ):
                        name = f"{outcome}-{design}-{variant}-{seed}"
                        fit = json.loads((ROOT / "fits" / f"{name}.json").read_text())
                        if fit["source_sha256"] != digest or (
                            fit["outcome"],
                            fit["design"],
                            fit["variant"],
                            fit["seed"],
                        ) != (outcome, design, variant, seed):
                            raise ValueError(f"Wrong fit for {name}")
                        with np.load(
                            ROOT / "weights" / f"{name}.npz", allow_pickle=False
                        ) as f:
                            draws = f["draws"]
                            if not np.array_equal(draws.mean(axis=1), fit["mean"]):
                                raise ValueError(f"Wrong readout for {name}")
                            by_arm.update(zip(fit["arms"], draws, strict=True))
                    samples.append(np.stack([by_arm[0], by_arm[1]]))
                draws = np.concatenate(samples, axis=1)
                means = draws.mean(axis=1)
                key = f"{method} {variant}"
                forecasts[key] = float(means[1] - means[0])
                diagnostics[key] = {
                    "arm_means": means.tolist(),
                    "arm_sd": draws.std(axis=1).tolist(),
                }
                if outcome == "adas":
                    for threshold in (0, 4):
                        diagnostics[key][f"at_least_{threshold}"] = (
                            (draws >= threshold).mean(axis=1).tolist()
                        )
        predictions[outcome] = forecasts
        calibration[outcome] = diagnostics
    return {
        "positive": "favors program",
        "source_sha256": digest,
        "forecast": predictions,
        "source_diagnostics": calibration,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    store("forecasts.json", predictions(), parser.parse_args().write)
