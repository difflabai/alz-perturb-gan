"""Generate and compare ways of combining 16 signals on development drugs only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from measurements import HERE, digest, freeze_path, load_panel
from predictors import (
    DRUG,
    GENERATED,
    MEASURED,
    NAMES,
    PLAIN,
    RIDGE,
    data,
    forecasts,
    regression,
)
from release import RELEASE, SEEDS, STEPS, network, recipe, spec

K = 10
KEEP = 24
CHECKPOINTS = (300, 750, 1200)
PRIMARY = "ParticleGAN"
REPEAT = "ParticleGAN repeat"
SWAP = "Measured substitute"
AVERAGE = "Example mean"
GAUSS = "Gaussian search"
RANDOM = "Random search"
BASE = [
    DRUG,
    "Fingerprint",
    "Three neighbors",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Linked measured",
    "Linked generated",
    "Full measured",
    "Full generated",
    PLAIN,
    RIDGE,
]
CONTROLS = [*BASE, AVERAGE, GAUSS, RANDOM, SWAP]
TITLES = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}


def top(scores, count=K):
    if not np.isfinite(scores).all() or len(scores) < count:
        raise ValueError("Incomplete ranking")
    return np.argsort(-scores, kind="stable")[:count]


def fitness(weights, features, observed, cutoff):
    scores = features @ weights.T
    order = np.argsort(-scores, axis=0, kind="stable")[:K]
    y = observed[order]
    passes = (y > cutoff[order]).sum(axis=0)
    mean = y.mean(axis=0)
    return np.lexsort((np.arange(len(weights)), -mean, -passes)), passes, mean, order


def stream(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def propose(examples, seed):
    """ALZ Unified v17 training on decision vectors only."""
    if examples.shape != (KEEP, 16) or not np.isfinite(examples).all():
        raise ValueError("Training weights")
    tensor = torch.tensor(examples, dtype=torch.float32)

    def net(n, m):
        return nn.Sequential(nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m))

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        setup = recipe()
        rule = setup[0]
        g = nn.Sequential(net(rule.z_dim, 16), nn.Tanh())
        d = net(16, 1)
        tr = network(seed, g, d, setup)
        rng = stream(seed + 11)
        for step in range(1, CHECKPOINTS[-1] + 1):
            ix = torch.randint(KEEP, (rule.batch_size,), generator=rng)
            try:
                tr.step(tensor.index_select(0, ix))
            except torch.linalg.LinAlgError as exc:
                raise RuntimeError(f"Numerical failure at step {step}") from exc
            if step in CHECKPOINTS:
                if tr.completed_steps != step:
                    raise ValueError("Incomplete update")
                weights = (
                    tr.sample(KEEP, generator=stream(seed + 12))
                    .detach()
                    .numpy()
                    .astype(float)
                )
                if not np.isfinite(weights).all() or np.abs(weights).max() > 1:
                    raise ValueError("Bad proposal")
                print(
                    "ParticleGAN",
                    seed,
                    step,
                    "mean SD",
                    weights.std(0).mean(),
                    flush=True,
                )
                yield step, weights


def search(u, x, table, features, seed, example_order="original"):
    train = (table.fold >= 0).to_numpy()
    y = x.development.to_numpy()
    if not np.array_equal(np.isfinite(y), train):
        raise ValueError("Unexpected outcomes")
    cut = table.cutoff.to_numpy()
    logs = []

    def screen(method, w, folds, count):
        use = table.fold.isin(folds).to_numpy()
        if not train[use].all():
            raise ValueError("Screen includes reserved drugs")
        order, passes, mean, idx = fitness(w, features[use], y[use], cut[use])
        sets = [tuple(sorted(t)) for t in idx.T]
        logs.append(
            {
                "method": method,
                "seed": seed,
                "stage": folds[-1] + 1,
                "n": len(w),
                "sd": w.std(0).mean(),
                "unique_rules": len(np.unique(w, axis=0)),
                "distinct_sets": len(set(sets)),
                "best_hits": passes[order[0]],
                "best_mean": mean[order[0]],
            }
        )
        return w[order[:count]]

    initial = np.random.default_rng(seed).uniform(-1, 1, size=(64, len(NAMES)))
    examples = screen("Initial", initial, [0, 1, 2], KEEP)
    chosen = {AVERAGE: examples.mean(0)}
    normal = np.random.default_rng(seed + 13).standard_normal((KEEP, KEEP))
    gaussian = chosen[AVERAGE] + normal @ (examples - chosen[AVERAGE]) / np.sqrt(
        KEEP - 1
    )
    proposals = {
        GAUSS: gaussian.clip(-1, 1),
        RANDOM: np.random.default_rng(seed + 14).uniform(-1, 1, size=examples.shape),
    }
    training = examples
    if example_order == "reverse":
        training = examples[::-1].copy()
    elif example_order == "draw":
        keep = {tuple(row) for row in examples}
        training = np.stack([row for row in initial if tuple(row) in keep])
    for step, v in propose(training, seed):
        name = PRIMARY if step == CHECKPOINTS[-1] else f"{PRIMARY} {step}"
        proposals[name] = v
    for name, w in proposals.items():
        best = screen(name, w, [3], 4)
        chosen[name] = screen(name, best, [4], 1)[0]
    if seed == SEEDS[1]:
        chosen = {k + " repeat": v for k, v in chosen.items()}
    log = pd.DataFrame(logs)
    data = {"examples": examples, **proposals}
    return chosen, log, data


def prepare(args):
    if not args.retry and os.environ.get("MKL_CBWR") != "COMPATIBLE":
        raise ValueError("Set MKL_CBWR=COMPATIBLE before loading torch")
    spec()
    cache = args.cache / args.study
    u, x, z = data(args.study, cache, args.bridge)
    if args.retry:
        if args.seed != 251 or not (cache / "predictions-22.csv").exists():
            raise ValueError("Repeat fit needs the first seed's frozen features")
        table = pd.read_csv(cache / "predictions-22.csv", float_precision="round_trip")
        if not table.key.equals(u.key):
            raise ValueError("Wrong feature order")
        features = np.tanh(
            10 * (table[list(NAMES)].to_numpy() - table["mean"].to_numpy()[:, None])
        )
    else:
        table, features = forecasts(u, x, z)
    chosen, stats, proposals = search(
        u, x, table, features, args.seed, args.example_order
    )
    (cache / f"example-order-{args.seed}.txt").write_text(args.example_order)
    np.savez_compressed(cache / f"proposals-{args.seed}.npz", **proposals)
    stats.to_csv(cache / f"search-{args.seed}.csv", index=False, float_format="%.17g")
    pd.DataFrame(chosen, index=NAMES).T.to_csv(
        cache / f"weights-{args.seed}.csv", index_label="method", float_format="%.17g"
    )
    table.to_csv(
        cache / f"predictions-{args.seed}.csv", index=False, float_format="%.17g"
    )


def verify_refits():
    t = pd.read_csv(HERE / "refits.csv")
    sub = HERE.parent
    stored = (
        sub
        / ("basal" if (sub / "basal/cohort.py").exists() else "current_v17")
        / "independent"
    )
    expected = set()
    for p in sorted(stored.glob("*.npz")):
        name, seed = p.stem.split("-")
        with np.load(p, allow_pickle=False) as f:
            for n in STEPS:
                expected.add(
                    (
                        name,
                        int(seed),
                        n,
                        str(f["training_sha256"].item()),
                        sha_bytes(f[f"support_{n}"]),
                    )
                )
    if (
        len(t) != len(expected)
        or not expected
        or t.max_change.ne(0).any()
        or set(t.iloc[:, :5].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("A generated CellGemma input needs a fresh forward pass")


def sha_bytes(values):
    from hashlib import sha256

    return sha256(values.tobytes()).hexdigest()


def order(u, table, chosen, y):
    valid = u.role.isin(["listed", "history"])
    fit = np.flatnonzero(u.role.eq("fit"))
    if not np.array_equal(np.isfinite(y), u.role.eq("fit")):
        raise ValueError("Unexpected outcomes")
    features = np.tanh(
        10 * (table[list(NAMES)].to_numpy() - table["mean"].to_numpy()[:, None])
    )
    results = table[[*NAMES, DRUG]].copy()
    for name, columns in [
        (RIDGE, list(range(16))),
        (PLAIN, [i for i in range(16) if i not in GENERATED]),
    ]:
        results[name] = regression(features, y[fit], fit, columns)
    for method, w in chosen.iterrows():
        results[method] = features @ w.to_numpy()
    swap = features.copy()
    swap[:, GENERATED] = swap[:, MEASURED]
    for suffix in ("", " repeat"):
        results[SWAP + suffix] = swap @ chosen.loc[PRIMARY + suffix].to_numpy()
    if not np.isfinite(results.to_numpy()).all():
        raise ValueError("Missing rank")
    scores = pd.concat([u[["key", "name", "role", "family"]], results], axis=1).loc[
        valid
    ]
    panel = scores[scores.role == "listed"]
    picks = {k: panel.key.iloc[top(panel[k].to_numpy())].tolist() for k in results}
    return scores, picks


def freeze(args):
    verify_refits()
    cache = args.cache / args.study
    u = load_panel()

    def combine(item, **kwargs):
        return pd.concat(
            [
                pd.read_csv(
                    cache / f"{item}-{s}.csv", float_precision="round_trip", **kwargs
                )
                for s in SEEDS
            ]
        )

    weights = combine("weights", index_col="method")
    if not weights.index.is_unique or tuple(weights.columns) != NAMES:
        raise ValueError("Changed methods")
    inputs = pd.read_csv(cache / "inputs.csv", float_precision="round_trip")
    stats = json.loads((cache / "inputs.json").read_text())
    if stats["study"] != args.study or not inputs.key.equals(u.key):
        raise ValueError("Changed inputs")
    if len({digest(cache / f"predictions-{s}.csv") for s in SEEDS}) != 1:
        raise ValueError("Development fits changed across seeds")
    table = pd.read_csv(
        cache / f"predictions-{SEEDS[0]}.csv", float_precision="round_trip"
    )
    if not table.key.equals(u.key) or not table.fold.ge(0).equals(u.role.eq("fit")):
        raise ValueError("Panel mismatch")
    scores, picks = order(u, table, weights, inputs.development.to_numpy())
    area = freeze_path()
    area.mkdir(exist_ok=True, parents=True)

    def save(p, v):
        p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")

    def csv(p, v):
        v.to_csv(p, index=False, float_format="%.17g")

    (cut,) = table.loc[table.fold < 0, "cutoff"].unique()
    csv(HERE / "rankings.csv", scores)
    csv(HERE / "weights.csv", weights.reset_index())
    csv(HERE / "search.csv", combine("search"))
    csv(HERE / "inputs.csv", inputs)
    csv(HERE / "development.csv", table[table.fold >= 0])
    stats.update(
        release=RELEASE,
        recipe="unified_v17",
        seeds=list(SEEDS),
        cutoff=float(cut),
        setting="MKL_CBWR=COMPATIBLE for weight search",
        example_order={
            str(i): (cache / f"example-order-{i}.txt").read_text()
            if (cache / f"example-order-{i}.txt").exists()
            else "original"
            for i in SEEDS
        },
        checkpoints=list(CHECKPOINTS),
        forecast_sha256=digest(cache / f"predictions-{SEEDS[0]}.csv"),
        hashes={
            f: digest(HERE / f)
            for f in [
                "products.csv",
                "universe.csv",
                "inputs.csv",
                "refits.csv",
                "rankings.csv",
                "weights.csv",
                "search.csv",
                "development.csv",
            ]
        },
    )
    save(area / "picks.json", picks)
    stats["picks_sha256"] = digest(area / "picks.json")
    save(HERE / "freeze.json", stats)
    save(
        area / "round.json",
        {
            "title": TITLES[args.study] + " · finding listed medicines",
            "endpoint": f"Measured RNA opposition above {cut:.6f} at 24 hours in {stats['target_line']} at 10 µM. Full precision in freeze.json.",
            "design": f"Retrospective ranking of {int(u.role.eq('listed').sum())} listed drugs. All listed families excluded from fitting. Each method chooses ten. An RNA change alone cannot establish benefit.",
            "source": "research/treatment/repurpose/PROTOCOL.md",
        },
    )
    print("Frozen", len(picks), "methods", cut, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=list(TITLES))
    parser.add_argument("cache", type=Path)
    parser.add_argument("bridge", type=Path)
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Numerical retry of seed 251 using fixed predictions",
    )
    parser.add_argument(
        "--example-order", choices=["original", "reverse", "draw"], default="original"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=list(SEEDS))
    group.add_argument("--freeze", action="store_true")
    opts = parser.parse_args()
    if opts.freeze:
        freeze(opts)
    else:
        prepare(opts)
