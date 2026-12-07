"""Reconstruct all draws at the published study head using the two ALZ conditions."""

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


def replay(name, variant, seed, spec):
    args = spec["variants"][variant].copy()
    lr = args.pop("lr")
    with (
        seeded_cpu_rng(seed),
        np.load(ROOT / "weights" / f"{name}-{variant}-{seed}.npz") as w,
    ):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **args),
        )
        for label, net in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            state = {}
            for k, v in net.state_dict().items():
                raw = w[f"{label}.{k}"]
                state[k] = (
                    torch.from_numpy(raw.copy())
                    if torch.is_tensor(v)
                    else json.loads(str(raw))
                )
            net.load_state_dict(state, strict=True)
        [noise] = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        noise.sigma = spec["draw_jitter"]
        draws = np.stack([model.sample(i, 4096, seed=8003 + seed) for i in range(2)])
        expected = draws[:, :, 0]
        np.testing.assert_array_equal(expected, w["draws"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_text())
    for name in ("fold-1", "fold0", "fold1", "fold2"):
        for var in spec["variants"]:
            for seed in spec["seeds"]:
                replay(name, var, seed, spec)
    print("Reconstructed the final draw arrays from all 16 saved models.")
