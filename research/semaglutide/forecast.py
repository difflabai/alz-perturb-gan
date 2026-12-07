"""Freeze EVOKE treatment and placebo CDR curves before comparing EVOKE+."""

import argparse
import hashlib
import json

import numpy as np
from progression import ARMS, ROOT, record


def forecasts():
    source = ROOT / "evoke.json"
    hashed = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {"observed": json.loads(source.read_text())["risk"]}
    edges = (np.linspace(-1, 1, 6)[:-1] + np.linspace(-1, 1, 6)[1:]) / 2
    for variant in ["primary", "challenger"]:
        cumulative = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as saved:
                if saved["training_input_sha256"].item() != hashed:
                    raise ValueError("Weights came from another distribution")
                draws = saved["draws"][:, :, 0]
            cumulative.append((draws[:, :, None] < edges).mean(axis=1))
        result[variant] = dict(
            zip(ARMS, np.mean(cumulative, axis=0).tolist(), strict=True)
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(ROOT / "forecasts.json", forecasts(), p.parse_args().write)
