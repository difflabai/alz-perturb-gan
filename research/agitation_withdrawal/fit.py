"""Train on a single acute trial and verify its frozen probabilities and network weights."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import torch
from data import ROOT, TRIALS, record, trial_data

sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit


def fit_source(trial, variant, seed, write):
    spec = json.loads(SPEC_FILE.read_bytes())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("ParticleGAN release or ALZ formulation changed")
    check_pypi(spec)
    n, events, digest = trial_data(trial)
    if min(n) < 2:
        raise ValueError("Fewer than two people in a training condition")
    weights = {}

    def keep_weights(step, model):
        if step == spec["updates"]:
            for part, module in [
                ("generator", model.G),
                ("critic", model.D),
                ("prior", model.prior),
            ]:
                for key, tensor in module.state_dict().items():
                    weights[f"{part}.{key}"] = (
                        tensor.detach().cpu().numpy().copy()
                        if torch.is_tensor(tensor)
                        else np.asarray(json.dumps(tensor, sort_keys=True))
                    )

    risk, _ = fit(spec, variant, seed, n, events, after_step=keep_weights)
    name = f"{trial}-{variant}-{seed}"
    checkpoint = ROOT / "weights" / (name + ".npz")
    if not weights:
        raise ValueError("No final network state was captured")
    if write:
        checkpoint.parent.mkdir(exist_ok=True)
        np.savez_compressed(checkpoint, **weights)
    else:
        with np.load(checkpoint, allow_pickle=False) as stored:
            if set(stored.files) != set(weights) or any(
                not np.array_equal(stored[k], v) for k, v in weights.items()
            ):
                raise ValueError("Network weight replay differs")
    record(
        ROOT / "fits" / (name + ".json"),
        {
            "trial": trial,
            "variant": variant,
            "seed": seed,
            "particle_gan": spec["release"],
            "source_sha256": digest,
            "formulation_sha256": ALZ_SPEC_SHA256,
            "draws": 4096,
            "symptom_draws": np.rint(risk * 4096).astype(int).tolist(),
        },
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", choices=TRIALS)
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit_source(a.trial, a.variant, a.seed, a.write)
