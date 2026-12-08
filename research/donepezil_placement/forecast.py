"""Forecast both memantine arms using only first-year no-memantine data."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from source import HERE, table


def fit_rates(step, setting, seed, arm, digest):
    with np.load(HERE / "weights" / f"{arm}-{setting}-{seed}.npz") as f:
        assert str(f["input_sha256"]) == digest and str(f["arm"]) == arm
        v = f[f"draws_{step}"].astype(float) * f["sd"] + f["mean"]
    assert v.shape == (4096, 2) and np.isfinite(v).all()
    increments = np.maximum(0, v[:, 1])
    months = []
    for m in range(1, 13):
        order = np.argsort(abs(v[:, 0] - m), kind="stable")
        months.append(increments[order[: len(v) // 4]].mean())
    return np.r_[months, np.repeat(increments.mean(), 36)]


def forecast(write):
    path = HERE / "source.csv"
    source = pd.read_csv(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    h = {arm: -np.diff(np.log1p(-block.risk)) for arm, block in source.groupby("arm")}
    groups = {}
    for setting in ["primary", "challenger"]:
        for step in [750, 1500, 3000]:
            for seed in [22, 251]:
                groups[setting, str(seed), step] = {
                    arm: fit_rates(step, setting, seed, arm, digest) for arm in h
                }
            groups[setting, "ensemble", step] = {
                arm: np.mean(
                    [groups[setting, str(s), step][arm] for s in [22, 251]], axis=0
                )
                for arm in h
            }
    groups["observed", "source", 0] = {
        arm: np.r_[inc, np.repeat(inc.mean(), 36)] for arm, inc in h.items()
    }
    groups["recent", "source", 0] = {
        arm: np.r_[inc, np.repeat(inc[-6:].mean(), 36)] for arm, inc in h.items()
    }
    pooled = np.mean(list(groups["observed", "source", 0].values()), axis=0)
    groups["pooled", "source", 0] = {arm: pooled for arm in h}
    frames = []
    for (method, seed, step), pair in groups.items():
        for future in (
            ["arm", "common"] if method not in ["recent", "pooled"] else ["arm"]
        ):
            for arm, raw in pair.items():
                inc = raw.copy()
                if future == "common":
                    inc[12:] = (pair["A"][12:] + pair["C"][12:]) / 2
                cum = np.r_[0, np.cumsum(inc)]
                frames.append(
                    pd.DataFrame(
                        {
                            "method": method,
                            "seed": seed,
                            "updates": step,
                            "future": future,
                            "action": "stop" if arm == "A" else "continue",
                            "month": np.arange(49),
                            "increment": np.r_[0, inc],
                            "risk": -np.expm1(-cum),
                        }
                    )
                )
    table(pd.concat(frames, ignore_index=True), "predictions.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    forecast(p.parse_args().write)
