"""Trace the released generator-step dispatch and compare matched-seed learned tensors."""

import hashlib
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

from learn import FORMULATION, ROOT, cohort, split
from trial import participants
from fit import ConditionalPGAN, TrainingSettings, seeded_cpu_rng

sys.path.insert(0, str(ROOT.parent / "baseline_prognosis"))
from compare_fits import compare

ROUTES = {
    ("_unified_v17/prior.py", "unified_v17_pullback_step"): "pullback",
    ("_unified_v17/loss.py", "g_loss"): "generator_loss",
    ("_unified_v17/loss.py", "_sinkhorn_slack"): "sinkhorn",
}


def probe(values, labels, variant):
    config = FORMULATION["variants"][variant].copy()
    lr = config.pop("lr")
    counts = Counter()
    seed = 22

    def profile(frame, event, _):
        if event == "call":
            code = frame.f_code
            relative = code.co_filename.rpartition("/particlegan/")[2]
            route = ROUTES.get((relative, code.co_name))
            if route:
                counts[route] += 1

    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            values.shape[1],
            len(np.unique(labels)),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**FORMULATION["settings"], **config),
        )
        if (model.trainer.loss.t1c.eps, model.trainer.loss.t1c.rho) != (
            config["rhbi_eps"],
            config["rhbi_rho"],
        ):
            raise ValueError("Transport settings did not reach the released loss")
        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            model.fit(values, labels, steps=4, min_condition_rows=2)
        finally:
            sys.setprofile(previous)
        weights = [
            p.detach().clone()
            for module in [model.G, model.D, model.prior]
            for p in module.parameters()
        ]
    return counts, weights


def compare_routes(geometry, values, labels):
    left, a = probe(values, labels, "primary")
    right, b = probe(values, labels, "challenger")
    if left != right:
        raise ValueError("Variants used different update routes")
    maxdiff = max((x - y).abs().max().item() for x, y in zip(a, b, strict=True))
    return dict(
        input=geometry,
        conditions=len(np.unique(labels)),
        steps=4,
        pullback_calls=left["pullback"],
        generator_loss_calls=left["generator_loss"],
        sinkhorn_calls=left["sinkhorn"],
        max_parameter_difference=maxdiff,
    )


def main():
    torch.set_num_threads(1)
    base = np.random.default_rng(321).normal(size=(32, 3))
    rows = []
    for geometry, values in (
        ("variable scalar", base[:, :1]),
        ("constant scalar", np.ones((32, 1))),
        ("two coordinates", base[:, :2]),
        ("three coordinates", base),
    ):
        for n_conditions in (1, 4):
            labels = np.arange(len(base)) % n_conditions
            rows.append(compare_routes(geometry, values, labels))
    data = participants()
    current = cohort()
    for f in (0, 1):
        older = data[data.arm.eq("control") & data.fold.ne(f)]
        x = older[["before", "covariate"]].to_numpy()
        scale = x.std(axis=0)
        scale[scale == 0] = 1
        y = older.after.to_numpy(dtype=float)
        joint = np.column_stack(
            ((x - x.mean(axis=0)) / scale, (y - y.mean()) / y.std())
        )
        receipt = json.loads(
            (
                ROOT.parent
                / "baseline_prognosis"
                / "fits"
                / f"fold-{f}"
                / "primary-22.json"
            ).read_text()
        )
        if (
            hashlib.sha256(joint.astype("<f8").tobytes()).hexdigest()
            != receipt["training_joint_sha256"]
        ):
            raise ValueError("Previous training input reconstruction failed")
        rows.append(
            compare_routes(
                f"original prognosis fold {f}", joint, np.zeros(len(y), dtype=int)
            )
        )
        train, _, _, _ = split(current, f)
        receipt = json.loads(
            (ROOT / "fits" / f"fold-{f}" / "primary-22.json").read_text()
        )
        labels = (
            (train.arm + "/" + train.group).map(receipt["conditions"].index).to_numpy()
        )
        values = (
            (train.after - train.before - receipt["center"]) / receipt["scale"]
        ).to_numpy()[:, None]
        rows.append(compare_routes(f"treatment change fold {f}", values, labels))
    pd.DataFrame(rows).to_csv(
        ROOT / "route_probe.csv", index=False, float_format="%.12g"
    )
    folders = [
        ROOT.parent / name / "fits" / f"fold-{f}"
        for name in ("baseline_prognosis", "conditioned_benefit")
        for f in (0, 1)
    ]
    compare(folders).to_csv(ROOT / "paired_fits.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
