"""Map final and intermediate ParticleGAN contrasts to the full measured RNA space."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from independent import retrieve
from reconstruction_data import BASE, setups
from v17 import HERE, SEEDS, STEPS, configuration, replay


def class_means(x, labels, donors):
    groups = []
    for label in (0, 1):
        take = labels == label
        frame = pd.DataFrame(x[take], index=donors[take])
        groups.append(frame.groupby(level=0).mean())
    return groups


def empirical(groups, shrink=False):
    a, b = groups
    delta = (b.mean() - a.mean()).to_numpy()
    if not shrink:
        return delta
    assert min(len(a), len(b)) >= 2
    noise = sum(g.var(ddof=1).sum() / len(g) for g in groups)
    overlap = a.index.intersection(b.index)
    if len(overlap):
        # Sampling variance of the unbalanced change of means, including paired covariance.
        assert len(overlap) >= 2
        first, second = (g.loc[overlap] - g.loc[overlap].mean() for g in groups)
        cov = (first * second).sum().sum() / (len(overlap) - 1)
        noise -= 2 * len(overlap) * cov / (len(a) * len(b))
    size = delta @ delta
    return float(np.clip(1 - noise / size, 0, 1)) if size else 0.0


def coefficient(z, x):
    z = np.asarray(z, dtype=float)
    x = np.asarray(x, dtype=float)
    z = z - z.mean(0)
    assert np.isfinite(z).all() and np.isfinite(x).all()
    assert z.shape[0] == x.shape[0] and np.linalg.matrix_rank(z) == z.shape[1]
    return np.linalg.solve(z.T @ z, z.T @ (x - x.mean(0)))


def check_load(space, seed):
    with np.load(BASE / "fit" / f"{space.name}-{seed}.npz") as state:
        assert state["training_sha256"].item() == space.signature()
        assert state["seed"].item() == seed
        replay(state)
        return {i: state[f"support_{i}"].astype(float) for i in STEPS}


def estimates(space, beta, xy):
    labels = space.labels
    donor = space.donor
    train = np.isin(donor, space.train)
    direct = class_means(xy[train], labels[train], donor[train])
    projected = class_means(
        space.coord[train].astype(float) @ beta, labels[train], donor[train]
    )
    observed = empirical(direct)
    pc = empirical(projected)
    for key, groups, difference in [
        ("direct", direct, observed),
        ("empirical", projected, pc),
    ]:
        yield key, 0, difference, 1.0
        shrink = empirical(groups, True)
        yield key + "_shrunk", 0, shrink * difference, shrink
    yield "zero", 0, np.zeros_like(observed), 0.0
    for method in ["conditional", "separate"]:
        pred = [
            check_load(space, seed)
            if method == "conditional"
            else retrieve(BASE, space, seed)
            for seed in SEEDS
        ]
        for step in STEPS:
            centers = np.mean([d[step].mean(axis=1) for d in pred], axis=0)
            yield method, step, (centers[1] - centers[0]) @ beta, 1.0


def metric(pred, held, mask):
    truth = empirical(held)[mask]
    p = pred[mask]
    product = np.linalg.norm(truth) * np.linalg.norm(p)
    a, b = (g.to_numpy()[:, mask] @ p for g in held)
    gap = b[:, None] - a[None, :]
    return {
        "genes": int(mask.sum()),
        "mse": np.square(p - truth).mean(),
        "cosine": (p @ truth) / product if product else np.nan,
        "auc": ((gap > 0) + 0.5 * (gap == 0)).mean(),
        "relative_norm": np.linalg.norm(p) / np.linalg.norm(truth),
    }


def compare(folder):
    torch.set_num_threads(1)
    configuration()
    results = []
    vectors = {}
    seen = set()
    for space, x, z, mask, idx in setups(folder):
        space.validate()
        assert not seen.intersection(space.test)
        seen.update(space.test)
        # All fitted scores must be recoverable from training-defined genes and axes.
        assert len(x) == len(z) and x.columns.is_unique and np.isfinite(z).all()
        np.testing.assert_allclose(z[idx], space.coord, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.cov(z[mask].T), np.eye(z.shape[1]), atol=1e-6)
        assert np.array_equal(mask[idx], np.isin(space.donor, space.train))
        xy = x.to_numpy(dtype=float)
        beta = coefficient(z[mask], xy[mask])
        held = ~mask[idx]
        ground = class_means(xy[idx][held], space.labels[held], space.donor[held])
        absent = ~x.columns.isin(space.genes)
        assert (~absent).sum() == 256
        for name, step, pred, factor in estimates(space, beta, xy[idx]):
            assert np.isfinite(pred).all()
            if step in [0, STEPS[-1]] and name in [
                "conditional",
                "separate",
                "direct",
                "empirical",
            ]:
                vectors[space.name + "-" + name] = pd.Series(pred, index=x.columns)
            meta = {
                "fold": space.name,
                "training": len(space.train),
                "held": len(space.test),
                "reference": len(ground[0]),
                "case": len(ground[1]),
                "method": name,
                "step": step,
                "shrink": factor,
            }
            for scope, keep in [
                ("all", np.ones(len(absent), bool)),
                ("outside", absent),
            ]:
                results.append(dict(**meta, scope=scope, **metric(pred, ground, keep)))
    frame = pd.DataFrame(results)
    avg = (
        frame.groupby(["scope", "method", "step"], sort=False)
        .agg(
            mse=("mse", "mean"),
            cosine=("cosine", "mean"),
            worst=("cosine", "min"),
            auc=("auc", "mean"),
            relative_norm=("relative_norm", "mean"),
        )
        .reset_index()
    )
    avg["best_baseline"] = avg.scope.map(avg[avg.step == 0].groupby("scope").mse.min())
    avg["gain"] = 1 - avg.mse / avg.best_baseline
    avg["passes"] = avg.step.eq(STEPS[-1]) & avg.gain.gt(0) & avg.worst.gt(0)
    return frame, avg, pd.DataFrame(vectors).rename_axis("gene")


def save(name, x, write):
    path = HERE / name
    txt = x.to_csv(index=False, lineterminator="\n", float_format="%.10g").encode()
    if write:
        path.write_bytes(gzip.compress(txt, mtime=0) if name.endswith(".gz") else txt)
    else:
        actual = (
            gzip.decompress(path.read_bytes())
            if name.endswith(".gz")
            else path.read_bytes()
        )
        if actual != txt:
            raise ValueError(f"Replay differs for {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    detail, mean, predicted = compare(args.folder)
    save("recon_folds.csv", detail, args.write)
    save("recon_summary.csv", mean, args.write)
    save("recon_vectors.csv.gz", predicted.reset_index(), args.write)
    print(mean[mean.step.isin([0, STEPS[-1]])].round(6).to_string(index=False))
