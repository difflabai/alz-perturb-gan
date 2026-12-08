"""Lock app predictions at enrollment and review priorities after the first week."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cohort import ARMS, INPUTS, WEEKS, design, read_columns, table, training
from fit import SPEC_FILE, archive
from fit_joint import restore
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from train import seeded_cpu_rng


def near(x, y, queries, count):
    estimates = []
    for q in queries:
        d = ((x - q) ** 2).sum(axis=1)
        edge = np.partition(d, count - 1)[count - 1]
        closer, tie = d < edge, d == edge
        weight = closer + tie * ((count - closer.sum()) / tie.sum())
        estimates.append(np.average(y, weights=weight))
    return np.asarray(estimates)


def priorities(scores):
    k = len(scores) // 3
    if k == 0:
        return np.zeros(len(scores))
    edge = np.partition(scores, k - 1)[k - 1]
    closer, tie = scores < edge, scores == edge
    return closer + tie * ((k - closer.sum()) / tie.sum())


def predict(cache, write):
    spec = json.loads(SPEC_FILE.read_text())
    cpus = os.sched_getaffinity(0)
    torch.set_num_threads(1)
    held = read_columns(cache, design(cache).query("held"), [WEEKS[0]])
    frames = []
    coverage = []
    for arm, (raw, meta) in training(cache).items():
        assert not set(meta["train_ids"]) & set(held.index)
        draws = {}
        for variant in spec["variants"]:
            for seed in spec["seeds"]:
                with np.load(archive(arm, variant, seed)) as a:
                    for k, v in meta.items():
                        np.testing.assert_array_equal(a[k], v)
                    with seeded_cpu_rng(seed):
                        model = restore(a, spec, variant, seed, cpus)
                        fixed, fresh = [
                            model.sample(0, 4096, seed=seed + offset).astype(np.float32)
                            for offset in (8003, 9003)
                        ]
                    np.testing.assert_array_equal(a["draws_3000"], fixed)
                    assert not np.array_equal(fixed, fresh)
                    for step, s in [
                        ("750", a["draws_750"]),
                        ("1500", a["draws_1500"]),
                        ("3000", fixed),
                        ("fresh", fresh),
                    ]:
                        draws[variant, seed, step] = s.astype(float)
        for stage, cols, patients in [
            ("enroll", INPUTS, held),
            (
                "review",
                [*INPUTS, WEEKS[0]],
                held[held.arm.eq(arm)].dropna(subset=[WEEKS[0]]),
            ),
        ]:
            dim = len(cols)
            x, y = raw[:, :dim], raw[:, -1]
            scaler = StandardScaler().fit(x)
            q = scaler.transform(patients[cols].to_numpy())
            xz = scaler.transform(x)
            result = {
                "mean": np.repeat(y.mean(), len(q)),
                "neighbors": near(xz, y, q, 5),
                "ridge": Ridge(alpha=1).fit(xz, y).predict(q),
            }
            bag = {}
            for (variant, seed, step), s in draws.items():
                values = near(s[:, :dim], s[:, -1], q, 128) * y.std() + y.mean()
                bag.setdefault(f"{variant}_{step}", []).append(values)
                if step == "3000":
                    box = ((q >= s[:, :dim].min(0)) & (q <= s[:, :dim].max(0))).all(1)
                    real = ((q >= xz.min(0)) & (q <= xz.max(0))).all(1)
                    coverage.append(
                        (ARMS[arm], stage, variant, seed, len(q), real.sum(), box.sum())
                    )
            result.update({k: np.mean(v, axis=0) for k, v in bag.items()})
            if stage == "review":
                result["direct_week1"] = patients[WEEKS[0]].to_numpy()
            for method, estimate in result.items():
                frames.append(
                    pd.DataFrame(
                        {
                            "person": patients.index,
                            "arm": arm,
                            "stage": stage,
                            "method": method,
                            "estimate": np.clip(estimate, 0, 1),
                        }
                    )
                )
    f = pd.concat(frames, ignore_index=True)
    table("forecasts.csv", f, write)
    enroll = f[f.stage.eq("enroll")].pivot(
        index=["person", "method"], columns="arm", values="estimate"
    )
    enroll.columns = ["recorder", "reminder"]
    enroll["gain"] = enroll.reminder - enroll.recorder
    for pct in [0, 10, 15, 20]:
        enroll[f"offer{pct}"] = (
            enroll.gain > 0 if pct == 0 else enroll.gain >= pct / 100
        )
    table("app_choices.csv", enroll.reset_index(), write)
    review = f[f.stage.eq("review")].copy()
    review["slot"] = review.groupby("method").estimate.transform(
        lambda s: priorities(s.to_numpy())
    )
    table("review_slots.csv", review.drop(columns="stage"), write)
    table(
        "support.csv",
        pd.DataFrame(
            coverage,
            columns=[
                "arm",
                "stage",
                "variant",
                "seed",
                "queries",
                "observed_box",
                "synthetic_box",
            ],
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    predict(a.cache, a.write)
