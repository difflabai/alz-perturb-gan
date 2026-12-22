"""Fit a fixed family of ParticleGAN proposers. The held disease supplies no training labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from particlegan import GANTrainer, get_recipe, init
from torch import nn

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_inputs as inp
    import rank_transfer_rank as r
require_local(inp, r)
f = r.f
s = f.src
D = s.HELD
OUT = inp.OUT
HERE = s.HERE
STEPS = (0, 300, 750, 1200)
OBJECTIVES = (
    "original",
    "soft",
    "soft_first",
    "soft_permuted",
    "original_measured",
    "soft_measured",
    "synthetic",
)
CAPPED = ("magnitude", "first", "permuted", "magnitude_measured")
if D == "osteo":
    OBJECTIVES += CAPPED
DESIGNS = ("alz", "controller", "alz_tanh", "controller_linear")
BASELINES = ("starter", "mean_elite", "difference", "ridge")
MIN = 1e-12


def config(objective):
    if objective not in OBJECTIVES:
        raise ValueError("Unknown task")
    if objective.endswith("_measured"):
        return ("controller",)
    if objective in ("original", "synthetic"):
        return DESIGNS
    return DESIGNS[:2]


def scope(objective):
    if objective not in OBJECTIVES:
        raise ValueError("Unexpected objective")
    if objective.endswith("_measured"):
        return "without_generated"
    return "synthetic" if objective == "synthetic" else "both"


def combinations(include_synthetic=True):
    return [
        (o, v)
        for o in OBJECTIVES
        if include_synthetic or o != "synthetic"
        for v in config(o)
    ]


def jobs(include_synthetic=True):
    return [(o, v, k) for o, v in combinations(include_synthetic) for k in f.SEEDS]


def effects(people, x, groups, scores):
    if len(set(people)) != len(people) or not (
        len(people) == len(scores) == len(x) == len(groups)
    ):
        raise ValueError("Mismatched roster")
    if (
        not np.all(np.isfinite(x))
        or not np.all(np.isfinite(scores))
        or np.max(np.abs(scores)) > 1
    ):
        raise ValueError("Check values")
    pairs = []
    counts = defaultdict(float)
    for i, g in enumerate(groups):
        for j, h in enumerate(groups):
            diff = scores[i] - scores[j]
            if g != h and diff > MIN:
                counts[g, h] += diff
                pairs.append((i, j, diff))
    if not pairs:
        raise ValueError("No opposing comparisons")
    z = np.array([x[i] - x[j] for i, j, _ in pairs])
    w = np.array(
        [v / (len(counts) * counts[groups[i], groups[j]]) for i, j, v in pairs]
    )
    if not np.isclose(w.sum(), 1, atol=MIN, rtol=0):
        raise ValueError("Unequal weights")
    return z, w, [(people[i], people[j]) for i, j, _ in pairs]


def inputs(obj):
    selection = scope(obj)
    if obj in ("original", "original_measured", "synthetic"):
        return f.inputs(selection)
    t, _ = s.locked()
    values = inp.locked()
    features = f.make_blocks(t)
    arrays = []
    log = []
    weights = []
    k = (
        ("soft_first" if obj.endswith("first") else "soft")
        if obj.startswith("soft")
        else ("first" if obj == "first" else "magnitude")
    )
    for d in inp.OTHER:
        members = {
            a["parent"]: float(a[k]) for a in values if a["disease"] == d and a[k] != ""
        }
        roster, x, _ = features[d]
        ids = [i for i, r in enumerate(roster) if r["parent"] in members]
        people = [roster[i]["parent"] for i in ids]
        groups = [roster[i]["family"] for i in ids]
        scores = np.array([members[p] for p in people])
        if obj.endswith("permuted"):
            seed = f.BASE + 133 + list(s.COUNT).index(d)
            scores = np.random.default_rng(seed).permutation(scores)
        z, w, pairs = effects(people, f.project(x[ids], selection), groups, scores)
        arrays.append(z)
        weights.append(w)
        log.extend((d, i, j) for i, j in pairs)
    z = np.vstack(arrays)
    w = np.concatenate(weights) / len(weights)
    start = f.starters(selection)
    _, _, order = f.quality(z, w, start)
    elite = start[order[:24]]
    if (
        elite.shape != (24, 16)
        or not np.isfinite(elite).all()
        or np.abs(elite).max() > 1
    ):
        raise ValueError("Incorrect conditioning examples")
    return z, w, log, start, elite


def network(kind, seed):
    if kind == "alz":
        return f.network(seed)
    if kind not in DESIGNS or seed not in f.SEEDS:
        raise ValueError("Unknown model")
    spec = f.active_release.configuration()
    alt = kind.startswith("controller")
    if alt:
        recipe = get_recipe(
            "unified_v17", batch_size=128, z_dim=12, num_particles=256, total_steps=1200
        )
    else:
        params = spec["variants"]["primary"].copy()
        sigma = params.pop("prior_sigma")
        recipe = get_recipe("unified_v17", **spec["settings"], **params)

    def block(n, m, k, limit=False):
        parts = [nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m)]
        if limit:
            parts.append(nn.Tanh())
        return init.deterministic_orthogonal_(nn.Sequential(*parts), seed=k)

    generator = block(recipe.z_dim, 16, seed, kind in ("controller", "alz_tanh"))
    critic = block(16, 1, seed if alt else seed + 1)
    if alt:
        prior = init.deterministic_orthogonal_(recipe.make_prior(), seed=seed)
        return GANTrainer(recipe, generator, critic, prior=prior, seed=seed)
    return GANTrainer(
        recipe,
        generator,
        critic,
        prior=recipe.make_prior(sigma=sigma),
        seed=seed,
        serial_backward=True,
    )


def seed_model(kind, seed):
    torch.random.default_generator.manual_seed(seed)
    return network(kind, seed)


def checkpoints(name, seed, step):
    return f.name(name, seed, step)


def source(obj):
    result = {
        k.name: s.digest(k)
        for k in [
            Path(__file__),
            HERE / "rank_transfer_fit.py",
            HERE / "rank_transfer_rank.py",
            HERE / "active_release.py",
            HERE.parent / "formulation.active.json",
            HERE / "rank_transfer_precision.py",
        ]
    }
    if obj != "synthetic":
        result.update({"source.json": s.digest(OUT / "source.json")})
    return result


def summary(obj, kind, seed, rows, elite):
    if kind not in config(obj) or seed not in f.SEEDS:
        raise ValueError("Unexpected fit")
    return {
        "scope": obj + "-" + kind,
        "held": "artificial" if obj == "synthetic" else D,
        "seed": seed,
        "source": source(obj),
        "examples": s.sha(elite.tobytes()),
        "pairs": len(rows),
    }


def original(obj, kind, seed):
    if kind != "alz" or obj not in ("original", "synthetic"):
        return None
    return json.loads((r.MODEL / "release" / f"{scope(obj)}-{seed}.json").read_bytes())


def check_old(old, run):
    if old is None:
        return
    for k in ("seed", "pairs", "examples"):
        if old[k] != run[k]:
            raise ValueError("Changed original inputs")
    stored = [v for v in old["records"] if v["step"] <= STEPS[-1]]
    if stored != run["records"] or (
        old.get("failed_at", 3000) if old.get("failed_at", 3000) <= STEPS[-1] else None
    ) != run.get("failed_at"):
        raise ValueError("ALZ control changed")


def train(root, obj, kind, seed, parent=None):
    if root.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use an external directory")
    _, _, rows, _, elite = inputs(obj)
    meta = summary(obj, kind, seed, rows, elite)
    tag = meta["scope"]
    file = f"{tag}-{seed}.json"
    if (root / file).exists():
        raise ValueError("Duplicate job")
    if parent is not None:
        if not (parent / file).is_file() or root.resolve() == parent.resolve():
            raise ValueError("Unknown parent")
        meta["diagnostic"] = r.precise.proof("precision")
    meta.update(status="ok", records=[])
    batch = f.stream(seed + 11)
    data = torch.tensor(elite, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        net = seed_model(kind, seed)
        for step in range(STEPS[-1] + 1):
            try:
                if step:
                    index = torch.randint(24, (net.recipe.batch_size,), generator=batch)
                    net.step(data.index_select(0, index))
                if step not in STEPS:
                    continue
                if net.completed_steps != step:
                    raise RuntimeError("Training failed")
                a = f.generate(net, seed)
                digest = f.capture(net, root / checkpoints(tag, seed, step))
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                meta.update(status=type(error).__name__, failed_at=step)
                break
            meta["records"].append(
                {"step": step, "params": digest, "draws": s.sha(a.tobytes())}
            )
    if parent is None:
        check_old(original(obj, kind, seed), meta)
    else:
        r.precise.compare(json.loads((parent / file).read_bytes()), meta)
    s.store_json(root / file, meta, False)
    print(tag, seed, meta["status"], meta.get("failed_at", step), flush=True)


def setup():
    f.setup()
    r.locked()
    inp.locked()


def selected(include_synthetic, indices=None, parent=None):
    tasks = jobs(include_synthetic)
    if indices is None:
        indices = list(range(len(tasks)))
    if (
        not indices
        or len(set(indices)) != len(indices)
        or set(indices) - set(range(len(tasks)))
    ):
        raise ValueError("Specify unique jobs")
    for i in indices:
        obj, kind, seed = tasks[i]
        if parent is None or affected(parent, obj, kind):
            yield obj, kind, seed


def affected(parent, obj, kind):
    items = [
        json.loads((parent / f"{obj}-{kind}-{k}.json").read_bytes()) for k in f.SEEDS
    ]
    return any(r["status"] in {"_LinAlgError", "LinAlgError"} for r in items)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--wheel", required=True, type=Path)
    cli.add_argument("--no-synthetic", action="store_true")
    cli.add_argument("--index", nargs="+", type=int)
    args = cli.parse_args()
    setup()
    f.active_release.audit(args.wheel)
    for task in selected(not args.no_synthetic, args.index):
        train(args.folder, *task)
