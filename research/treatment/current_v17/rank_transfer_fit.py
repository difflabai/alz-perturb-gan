"""Fit 16 ranking preferences on the other diseases. No held outcomes are read."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from particlegan import GANTrainer, get_recipe, init
from torch import nn

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release
    import transfer_inputs as src
require_local(src, active_release)

SEEDS = (22, 251)
STEPS = (0, 300, 750, 1200, 3000)
BASE = 20261222
P = src.OUTPUT
SCOPES = (
    "both",
    *(k for k in src.COUNT if k != src.HELD),
    "without_generated",
    "targets",
    "shuffled",
    "synthetic",
)
GEN = [
    j
    for j, name in enumerate(src.FEATURES)
    if name == "generated" or name.endswith("_generated")
]
STD = list(range(16))
TOL = 1e-12


def midrank(y):
    if not np.isfinite(y).all():
        raise ValueError("Expected finite scores")
    v = y[:, None, :] - y[None, :, :]
    return np.sign(v).mean(axis=1)


def unit(x):
    y = np.asarray(x, dtype=float)
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n <= TOL):
        raise ValueError("No direction")
    return y / n


def active(scope):
    if scope not in SCOPES:
        raise ValueError("Unexpected training scope")
    if scope == "without_generated":
        return [i for i in STD if i not in GEN]
    return [0, 1, 2] if scope == "targets" else STD


def project(v, scope):
    projected = np.zeros_like(v)
    ids = active(scope)
    projected[..., ids] = v[..., ids]
    return projected


def make_blocks(t):
    data = {}
    for d in src.COUNT:
        a = sorted([r for r in t if r["disease"] == d], key=lambda r: r["parent"])
        raw = np.array([[float(r[k]) for k in src.FEATURES + ["enrolled"]] for r in a])
        raw = midrank(raw)
        data[d] = a, raw[:, :16], raw[:, 16]
    return data


def pair_data(x, labels, groups):
    # A positive-negative group pair gets one vote no matter how many drugs in it.
    pairs = [
        (i, j)
        for i in range(len(x))
        for j in range(len(x))
        if labels[i] == "pass" and labels[j] == "fail" and groups[i] != groups[j]
    ]
    if not pairs:
        raise ValueError("No comparisons between groups")
    keys = [(groups[i], groups[j]) for i, j in pairs]
    counts = Counter(keys)
    diffs = np.array([x[i] - x[j] for i, j in pairs])
    weights = np.array([1 / (len(counts) * counts[k]) for k in keys])
    return diffs, weights, pairs


def synthetic():
    rng = np.random.default_rng(BASE + 41)
    truth = np.tile([1.0, -1.0], 8) / 4

    def sample(n):
        x = midrank(rng.normal(size=(n, 16)))
        labels = np.where(x @ truth >= 0, "pass", "fail")
        return x, labels

    train, labels = sample(80)
    test, y = sample(160)
    return train, labels, test, y, truth


def training(scope, t, y):
    src.validate(t, y)
    if scope not in SCOPES:
        raise ValueError("Check source studies")
    if scope == "synthetic":
        x, r, _, _, _ = synthetic()
        z, w, pairs = pair_data(x, r, np.arange(len(x)))
        return z, w, [("synthetic", i, j) for i, j in pairs]
    arrays = []
    masses = []
    sources = []
    labels = {r["parent"]: r["outcome"] for r in y}
    by_disease = make_blocks(t)
    for k, d in enumerate(src.COUNT):
        if d == src.HELD or (scope in src.COUNT and d != scope):
            continue
        roster, x, _ = by_disease[d]
        keep = [i for i, r in enumerate(roster) if r["parent"] in labels]
        names = [roster[i]["parent"] for i in keep]
        groups = [roster[i]["family"] for i in keep]
        s = [labels[p] for p in names]
        if scope == "shuffled":
            s = np.random.default_rng(BASE + 133 + k).permutation(s).tolist()
        z, w, pairs = pair_data(project(x[keep], scope), s, groups)
        arrays.append(z)
        masses.append(w)
        sources.extend((d, names[i], names[j]) for i, j in pairs)
    return np.vstack(arrays), np.concatenate(masses) / len(masses), sources


def starters(scope):
    # Retain multiplicities after removing inputs, just as in generator training.
    eye = np.eye(16)
    means = [
        eye.mean(0),
        *(eye[i : i + 3].mean(0) for i in range(0, 15, 3)),
        eye[1:15:3].mean(0),
        eye[GEN].mean(0),
    ]
    rng = np.random.default_rng(BASE)
    x = project(np.vstack([eye, means, rng.uniform(-1, 1, (40, 16))]), scope)
    if x.shape != (64, 16):
        raise ValueError("Unexpected budget")
    return x[np.linalg.norm(x, axis=1) > TOL]


def quality(z, w, bank):
    # Unit directions put the tie-break on the same scale for every proposal.
    diffs = z @ unit(bank).T
    ok = np.where(np.abs(diffs) <= TOL, 0.5, (diffs > 0).astype(float))
    accuracy = w @ ok
    margin = w @ diffs
    # Only discard floating-point noise when comparing ties.
    order = np.lexsort((np.arange(len(bank)), -margin.round(12), -accuracy.round(12)))
    return accuracy, margin, order


def inputs(scope):
    t, y = src.locked()
    z, w, log = training(scope, t, y)
    start = starters(scope)
    _, _, order = quality(z, w, start)
    elite = start[order[:24]]
    if (
        elite.shape != (24, 16)
        or not np.isfinite(elite).all()
        or abs(elite).max() > 1
        or not np.isclose(w.sum(), 1)
    ):
        raise ValueError("Invalid examples")
    return z, w, log, start, elite


def network(seed):
    cfg = active_release.configuration()
    if (
        cfg["recipe"] != "unified_v17"
        or cfg["release"] != "0.19.1"
        or tuple(cfg["seeds"]) != SEEDS
    ):
        raise ValueError("Changed ALZ setup")
    params = cfg["variants"]["primary"].copy()
    sigma = params.pop("prior_sigma")
    rule = get_recipe("unified_v17", **cfg["settings"], **params)

    def block(n, m, k):
        net = nn.Sequential(nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m))
        init.deterministic_orthogonal_(net, seed=k)
        return net

    return GANTrainer(
        rule,
        block(rule.z_dim, 16, seed),
        block(16, 1, seed + 1),
        prior=rule.make_prior(sigma=sigma),
        seed=seed,
        serial_backward=True,
    )


def stream(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


@torch.no_grad()
def generate(tr, seed):
    v = tr.sample(24, generator=stream(seed + 12)).numpy().astype(float)
    if v.shape != (24, 16) or not np.isfinite(v).all():
        raise FloatingPointError("Invalid proposal")
    return v


def capture(tr, path):
    arrays = {
        f"{prefix}.{k}": v.detach().cpu().numpy().copy()
        if torch.is_tensor(v)
        else np.array(json.dumps(v, allow_nan=False, sort_keys=True))
        for prefix, block in (("G", tr.G), ("prior", tr.prior))
        for k, v in block.state_dict().items()
    }
    if any(
        v.dtype.hasobject or (v.dtype.kind != "U" and not np.isfinite(v).all())
        for v in arrays.values()
    ):
        raise FloatingPointError("Invalid checkpoint")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(path, **arrays)
    return src.digest(path)


def restore(path, seed, expected):
    if src.digest(path) != expected:
        raise ValueError("Changed weights")
    tr = network(seed)
    with np.load(path, allow_pickle=False) as items:
        for prefix, block in (("G", tr.G), ("prior", tr.prior)):
            block.load_state_dict(
                {
                    k: torch.from_numpy(items[f"{prefix}.{k}"])
                    if torch.is_tensor(v)
                    else json.loads(str(items[f"{prefix}.{k}"]))
                    for k, v in block.state_dict().items()
                },
                strict=True,
            )
    return generate(tr, seed)


def fingerprint():
    return {p.name: src.digest(p) for p in (src.PROOF, Path(__file__))}


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def name(scope, seed, step):
    return f"{scope}-{seed}-{step}.npz"


def train(root, scope, seed):
    _, _, pairs, _, elite = inputs(scope)
    result = {
        "scope": scope,
        "seed": seed,
        "source": fingerprint(),
        "examples": src.sha(elite.tobytes()),
        "pairs": len(pairs),
        "status": "ok",
        "records": [],
    }
    batch = stream(seed + 11)
    real = torch.tensor(elite, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = network(seed)
        for step in range(max(STEPS) + 1):
            try:
                if step:
                    index = torch.randint(24, (net.recipe.batch_size,), generator=batch)
                    net.step(real.index_select(0, index))
                if step not in STEPS:
                    continue
                if net.completed_steps != step:
                    raise RuntimeError("Skipped step")
                raw = generate(net, seed)
                path = root / name(scope, seed, step)
                digest = capture(net, path)
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                result.update(status=type(error).__name__, failed_at=step)
                break
            result["records"].append(
                {
                    "step": step,
                    "params": digest,
                    "draws": src.sha(raw.tobytes()),
                    "samples": raw.tolist(),
                }
            )
    src.store_json(root / f"{scope}-{seed}.json", result, False)
    print(scope, seed, result["status"], len(result["records"]), flush=True)


def jobs():
    return [(scope, seed) for scope in SCOPES for seed in SEEDS]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--index", nargs="+", type=int, default=list(range(len(jobs()))))
    args = cli.parse_args()
    if (
        args.folder.resolve().is_relative_to(src.HERE.parents[2])
        or set(args.index) - set(range(len(jobs())))
        or len(set(args.index)) != len(args.index)
    ):
        cli.error(
            "Use distinct job numbers and a working directory outside the repository"
        )
    setup()
    active_release.audit(args.wheel)
    for i in args.index:
        train(args.folder, *jobs()[i])
