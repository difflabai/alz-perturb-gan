"""Trace the treatment indicator through stored generators and critics on matched inputs."""

import argparse
import json
import os

import numpy as np
import torch
from fit import (
    SPEC_FILE,
    TRIAL,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    dataset,
    filename,
    seeded_cpu_rng,
)
from forecast import table


def restore(module, prefix, archive):
    state = {}
    for key, original in module.state_dict().items():
        value = archive[f"{prefix}.{key}"]
        state[key] = (
            torch.from_numpy(value.copy())
            if torch.is_tensor(original)
            else json.loads(str(value))
        )
    module.load_state_dict(state, strict=True)


@torch.no_grad()
def trace(write):
    spec = json.loads(SPEC_FILE.read_bytes())
    rows = []
    affinity = os.sched_getaffinity(0)
    for case, fold in [("clinical", i) for i in range(3)] + [
        ("positive", 0),
        ("sham", 0),
    ]:
        for seed in [22, 251]:
            p = (
                TRIAL / "weights" / f"fold{fold}-primary-{seed}.npz"
                if case == "clinical"
                else filename(case, fold, "shared", "primary", seed)
            )
            cfg = spec["variants"]["primary"].copy()
            lr = cfg.pop("lr")
            with np.load(p) as saved, seeded_cpu_rng(seed):
                model = ConditionalPGAN(
                    3,
                    2,
                    seed,
                    recipe_name=spec["recipe"],
                    learning_rate=lr,
                    settings=TrainingSettings(**spec["settings"], **cfg),
                )
                os.sched_setaffinity(0, affinity)
                for name, module in [
                    ("generator", model.G),
                    ("critic", model.D),
                    ("prior", model.prior),
                ]:
                    restore(module, name, saved)
                (noise,) = (
                    m
                    for m in model.prior.modules()
                    if isinstance(m, NormalNoiseManipulator)
                )
                noise.sigma = spec["draw_jitter"]
                raw, _, _ = dataset(case, fold)
                critic_input = torch.tensor(
                    (raw - saved["mean"]) / saved["sd"], dtype=torch.float32
                )
                gs, ds, draws, logits = [], [], [], []

                def collect_g(_module, x, seen=gs):
                    seen.append(x[0].clone())

                def collect_d(_module, x, seen=ds):
                    seen.append(x[0].clone())

                g_hook = model.G.net[0].register_forward_pre_hook(collect_g)
                d_hook = model.D.net[0].register_forward_pre_hook(collect_d)
                try:
                    for arm in [0, 1]:
                        draws.append(model.sample(arm, 4096, seed=8003 + seed))
                        logits.append(model.D(critic_input).numpy())
                finally:
                    g_hook.remove()
                    d_hook.remove()
                archived = saved[
                    "standard_draws_3000" if case == "clinical" else "draws_3000"
                ]
                np.testing.assert_array_equal(draws, archived)
                for inputs in [gs, ds]:
                    assert len(inputs) == 2 and torch.equal(
                        inputs[0][:, :-2], inputs[1][:, :-2]
                    )
                    for arm in [0, 1]:
                        assert (
                            inputs[arm][:, -2 + arm].eq(1).all()
                            and inputs[arm][:, -2 + 1 - arm].eq(0).all()
                        )
                dx = np.abs(draws[1] - draws[0])
                values = np.vstack(draws).std(axis=0)
                rows.append(
                    {
                        "case": case,
                        "fold": fold,
                        "seed": seed,
                        "matched_latents": len(gs[0]),
                        "matched_critic_rows": len(ds[0]),
                        "mean_absolute_adas_shift": dx[:, 1].mean(),
                        "mean_absolute_dsrs_shift": dx[:, 2].mean(),
                        "adas_shift_over_generated_sd": dx[:, 1].mean() / values[1],
                        "dsrs_shift_over_generated_sd": dx[:, 2].mean() / values[2],
                        "mean_absolute_critic_logit_shift": np.abs(
                            logits[1] - logits[0]
                        ).mean(),
                    }
                )
    table(rows, "label_trace.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    trace(p.parse_args().write)
