"""Replay every final hallucination-conditioned draw from the saved generator and prior."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import (
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)

N_GROUPS = 4


def verify(fold, variant, seed, spec):
    conf = spec["variants"][variant].copy()
    lr = conf.pop("lr")
    with (
        seeded_cpu_rng(seed),
        np.load(ROOT / "weights" / f"{fold}-{variant}-{seed}.npz") as w,
    ):
        model = ConditionalPGAN(
            1,
            N_GROUPS,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **conf),
        )
        for label, net in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            state = {}
            for key, current in net.state_dict().items():
                raw = w[f"{label}.{key}"]
                state[key] = (
                    torch.from_numpy(raw.copy())
                    if torch.is_tensor(current)
                    else json.loads(str(raw))
                )
            net.load_state_dict(state, strict=True)
        (jitter,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        jitter.sigma = spec["draw_jitter"]
        draws = np.stack(
            [model.sample(g, 4096, seed=8003 + seed) for g in range(N_GROUPS)]
        )
        np.testing.assert_array_equal(draws, w["draws"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    specification = json.loads(SPEC_FILE.read_text())
    for variant in specification["variants"]:
        for seed in specification["seeds"]:
            for fold in ["full", *map(str, range(8))]:
                verify(fold, variant, seed, specification)
    print("Reconstructed every final relapse-risk draw from all 36 fitted states.")
