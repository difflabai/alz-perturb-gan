"""Forecast binding from training labels and query structures, with no calibration or test labels."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "replication_priorities"))
from clinical_events.evaluate import table
from risk_readout.train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi

from paper_watch.alztest.harness import (
    ConditionalPGAN,
    TrainingSettings,
    seeded_cpu_rng,
)

FEATURES = [
    "mass",
    "logp",
    "polar_surface",
    "donors",
    "acceptors",
    "rotors",
    "aromatic_rings",
    "fraction_sp3",
]
LIMIT = -np.log10(0.0005)


def inputs(work):
    structure = pd.read_csv(work / "structures.csv")
    train = structure[structure.partition == "train"].merge(
        pd.read_csv(work / "train.csv"), validate="one_to_one", on="parent"
    )
    cases = pd.read_csv(work / "cases.csv")
    query = pd.concat(
        [
            structure[structure.partition != "train"].assign(drug=""),
            cases.assign(partition="case"),
        ],
        ignore_index=True,
    )
    if set(train.scaffold) & set(query.scaffold):
        raise ValueError("Scaffold leakage")
    return train, query


def run_gan(train, query, variant, seed, verify):
    import torch
    from particlegan.priors import NormalNoiseManipulator

    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Installed version or reference formulation differs")
    if verify:
        check_pypi(spec)
    options = spec["variants"][variant].copy()
    learning_rate = options.pop("lr")
    scaler = StandardScaler().fit(train[[*FEATURES, "binding"]].to_numpy())
    data = scaler.transform(train[[*FEATURES, "binding"]].to_numpy())
    torch.set_num_threads(1)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            data.shape[1],
            1,
            seed,
            learning_rate=learning_rate,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **options),
        )
        model.fit(data, np.zeros(len(data), dtype=int), spec["updates"])
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete training")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        original = noise.sigma
        try:
            noise.sigma = spec["draw_jitter"]
            draws = model.sample(0, 8192, seed=8003 + seed)
        finally:
            noise.sigma = original
    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite joint sample")
    x = (query[FEATURES].to_numpy() - scaler.mean_[:-1]) / scaler.scale_[:-1]
    _, ix = cKDTree(draws[:, :-1]).query(x, k=32)
    return np.median(draws[ix, -1], axis=1) * scaler.scale_[-1] + scaler.mean_[-1]


def comparators(train, query):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    scaler = StandardScaler().fit(train[FEATURES])
    x = scaler.transform(train[FEATURES])
    q = scaler.transform(query[FEATURES])
    y = train.binding.to_numpy()
    forest = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=22, n_jobs=1
    )
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(smiles):
        return generator.GetFingerprint(Chem.MolFromSmiles(smiles))

    fingerprints = [fp(smiles) for smiles in train.parent]
    nearest = []
    for smiles in query.parent:
        sim = DataStructs.BulkTanimotoSimilarity(fp(smiles), fingerprints)
        # Training parents are ordered by canonical SMILES, including for ties.
        indices = np.argsort(-np.array(sim), kind="stable")[:5]
        nearest.append(np.median(y[indices]))
    return {
        "median": np.repeat(np.median(y), len(q)),
        "ridge": Ridge(alpha=10).fit(x, y).predict(q),
        "forest": forest.fit(x, y).predict(q),
        "neighbors": nearest,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("method", choices=["primary", "challenger", "comparators"])
    cli.add_argument("--seed", type=int, choices=[22, 251])
    cli.add_argument("--check-pypi", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    train, query = inputs(args.work)
    if args.method == "comparators":
        methods = comparators(train, query)
        fname = "comparators.csv"
    else:
        if args.seed is None:
            cli.error("Specify the ALZ seed")
        methods = {
            args.method: run_gan(train, query, args.method, args.seed, args.check_pypi)
        }
        fname = f"{args.method}_{args.seed}.csv"
    cols = ["partition", "parent", "drug"]
    output = []
    for i, r in enumerate(query.itertuples()):
        # Preserve each untrimmed seed here. Apply the assay bounds after averaging seeds.
        output.append(
            [
                r.partition,
                r.parent,
                r.drug,
                *[f"{float(vals[i]):.9f}" for vals in methods.values()],
            ]
        )
    table(HERE / fname, [*cols, *methods], output, args.write)


if __name__ == "__main__":
    main()
