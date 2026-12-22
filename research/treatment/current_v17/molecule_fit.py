"""Fit literal ParticleGAN v17 joint models to training families only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from particlegan import GANTrainer, get_recipe, init
from torch import nn

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_data as m
require_local(m)
a, s, old, HERE, D, P = m.a, m.s, m.previous, m.HERE, m.D, m.P
# arm: (molecular input, add noise to training batches, half sample)
ARMS = {
    "molecule": ("generated", False, False),
    "clinical": (None, False, False),
    "direct": ("direct", False, False),
    "projected": ("projected", False, False),
    "rotated": ("generated", False, False),
    "clinical_smooth": (None, True, False),
    "molecule_smooth": ("generated", True, False),
    "molecule_half": ("generated", False, True),
    "clinical_half": (None, False, True),
}
JOBS = [(arm, fold, seed) for arm in ARMS for fold in range(m.K) for seed in a.SEEDS]
STEPS = (0, *a.STEPS)
SOURCE = [
    Path(__file__),
    m.LOCK,
    HERE / "linked_fit.py",
    HERE / "linked_distance.py",
    HERE / "outside_fit.py",
    HERE / "active_release.py",
    HERE.parent / "formulation.active.json",
]


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = a.release.configuration()
    if (
        a.N != 4096
        or tuple(cfg["seeds"]) != a.SEEDS
        or cfg["recipe"] != a.METHODS["v17"]
        or STEPS != (0, 750, 1500, 3000)
    ):
        raise ValueError("Changed training protocol")


def model(seed, dim):
    if dim not in (2, 3) or seed not in a.SEEDS:
        raise ValueError("Unexpected model")
    torch.random.default_generator.manual_seed(seed)
    if dim == 2:
        return a.model(seed, "v17")
    cfg = a.release.configuration()
    settings = cfg["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    recipe = get_recipe(cfg["recipe"], **cfg["settings"], **settings)

    def net(n, k, i):
        v = nn.Sequential(
            nn.Linear(n, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, k)
        )
        return init.deterministic_orthogonal_(v, seed=i)

    return GANTrainer(
        recipe,
        net(recipe.z_dim, dim, seed),
        net(dim, 1, seed + 1),
        prior=recipe.make_prior(sigma=sigma),
        seed=seed,
        serial_backward=True,
    )


def encode(train, held, column, rotate=False):
    if "y" in held or any(
        set(train[k]) & set(held[k]) for k in ("key", "family", "trial")
    ):
        raise ValueError("Held labels or drug in training")
    keys = sorted(set(train.key))
    if (
        len(keys) < 3
        or (column is not None and column not in m.INPUTS)
        or (rotate and column != "generated")
    ):
        raise ValueError("Invalid input or insufficient drugs")
    if (
        not all(np.isfinite(v[m.INPUTS + ["x"]].values).all() for v in (train, held))
        or not np.isfinite(train.y.values).all()
    ):
        raise ValueError("Non-finite inputs")
    x = [train.x.to_numpy(float)]
    q = [held.x.to_numpy(float)]
    center = None
    if column:
        if any(v.groupby("key")[column].nunique().max() != 1 for v in (train, held)):
            raise ValueError("Molecular score varies within drug")
        original = train.groupby("key")[column].first().loc[keys].to_numpy(float)
        center = float(np.mean(original))
        values = dict(
            zip(keys, np.roll(original, 1) if rotate else original, strict=True)
        )
        x.append(train.key.map(values).to_numpy(float) - center)
        q.append(held[column].to_numpy(float) - center)
    block = np.stack([*x, train.y.to_numpy(float)], axis=1)
    raw = np.concatenate((block, -block))
    weight = 1.0 / train.groupby("key").key.transform("size").to_numpy(float)
    w = np.tile(weight, 2)
    w /= w.sum()
    sd = np.sqrt(w @ raw**2)
    if not np.isfinite(sd).all() or np.any(sd <= 1e-12):
        raise ValueError("Missing training variation")
    data = raw / sd
    query = np.stack(q, axis=1) / sd[:-1]
    np.testing.assert_allclose(w @ data, 0, rtol=0, atol=1e-12)
    if not np.isfinite(query).all():
        raise ValueError("Invalid held inputs")
    return {"z": data, "w": w, "sd": sd, "center": center, "query": query}


def inputs(df, arm, fold):
    column, _, half = ARMS[arm]
    train, held = m.split(df, fold, half)
    return train, held, encode(train, held, column, arm == "rotated")


def stream(data, arm, seed):
    return old.smooth.train_batches(
        data["z"], data["w"], "smooth" if ARMS[arm][1] else "direct", seed
    )


def tag(arm, fold, seed, step=None):
    root = f"{arm}-{fold}-{seed}"
    return root + ".json" if step is None else root + f"-{step}.npz"


def metadata(train, arm, fold, seed, data):
    if (arm, fold, seed) not in JOBS:
        raise ValueError("Unknown job")
    return {
        "held": D,
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "release": a.release.WHEEL_SHA256,
        "source": {p.name: s.digest(p) for p in SOURCE},
        "train": sorted(train.trial),
        "drugs": len(set(train.key)),
        "center": data["center"],
        "sd": list(map(float, data["sd"])),
        "matrix": s.sha(data["z"].tobytes()),
        "weights": s.sha(data["w"].tobytes()),
    }


@torch.no_grad()
def sample(net, seed, dim):
    # The original draw() enforces two outputs. Keep the identical random stream.
    (noise,) = [
        n for n in net.prior.modules() if isinstance(n, a.NormalNoiseManipulator)
    ]
    sigma = noise.sigma
    if sigma != 0.15:
        raise ValueError("Prior changed")
    try:
        noise.sigma = 0.25
        g = (
            net.sample(a.N, generator=torch.Generator().manual_seed(9065 + seed))
            .numpy()
            .astype(float)
        )
    finally:
        noise.sigma = sigma
    if g.shape != (a.N, dim) or not np.isfinite(g).all():
        raise FloatingPointError("Check draws")
    return g


def fit(root, df, arm, fold, seed):
    path = root / tag(arm, fold, seed)
    if root.resolve().is_relative_to(HERE.parents[2]) or path.exists():
        raise ValueError("Separate new external run required")
    root.mkdir(parents=True, exist_ok=True)
    train, _, data = inputs(df, arm, fold)
    receipt = metadata(train, arm, fold, seed, data)
    gen = stream(data, arm, seed)
    dim = len(data["sd"])
    receipt.update(records=[], status="ok")
    with torch.random.fork_rng(devices=[]):
        net = model(seed, dim)
        for step in range(STEPS[-1] + 1):
            try:
                if step:
                    net.step(next(gen))
                if step not in STEPS:
                    continue
                if net.completed_steps != step:
                    raise ValueError("Wrong step")
                g = sample(net, seed, dim)
                digest = old.archive(root / tag(arm, fold, seed, step), net)
            except (torch.linalg.LinAlgError, FloatingPointError) as exc:
                receipt.update(status=type(exc).__name__, failed_at=step)
                break
            receipt["records"].append(
                {"step": step, "params": digest, "draws": s.sha(g.tobytes())}
            )
            print(arm, fold, seed, step, flush=True)
    s.store_json(path, receipt, False)
    print(arm, fold, seed, receipt["status"], receipt.get("failed_at", ""), flush=True)


def check_data(x):
    for arm in ARMS:
        for fold in range(m.K):
            inputs(x, arm, fold)
    print(D, len(JOBS), "jobs ready", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--wheel", type=Path, required=True)
    arg.add_argument("--root", type=Path)
    arg.add_argument("--fit", type=int, nargs="+")
    args = arg.parse_args()
    setup()
    a.release.audit(args.wheel)
    rows = m.freeze(True, False)
    check_data(rows)
    if args.fit:
        if (
            not args.root
            or len(set(args.fit)) != len(args.fit)
            or set(args.fit) - set(range(len(JOBS)))
        ):
            arg.error("Specify job indices and an external folder")
        for i in args.fit:
            fit(args.root, rows, *JOBS[i])
