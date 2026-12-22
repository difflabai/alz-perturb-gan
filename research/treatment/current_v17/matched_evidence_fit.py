"""Forecast a fixed comparison using ParticleGAN and the same training drugs for each method."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_fit as previous
    import transfer_inputs as s
require_local(s, previous)
a = previous.a
smooth = previous.smooth
HERE = a.HERE
D = s.HELD
P = HERE / "same_question"
LOCK = P / "forecasts.json"
MODEL = P / "models"
KEYS = ["trial", "key", "drug", "x"]
FAMILY = {
    "copd": (
        "glycopyrronium",
        "aclidinium",
        "tiotropium",
        "umeclidinium",
        "revefenacin",
    ),
    "osteo": (
        "zoledronic acid",
        "alendronic acid",
        "ibandronic acid",
        "risedronic acid",
    ),
    "alz": ("galantamine", "rivastigmine"),
}[D]
KEY = {"copd": "CHEMBL1201335", "osteo": "zoledronic acid", "alz": "CHEMBL659"}[D]
DRUG = FAMILY[0]
ARMS = ("smooth", "plain", "unpaired", "half") + (("single",) if D != "alz" else ())
JOBS = tuple((k, n) for k in ARMS for n in a.SEEDS)
FILES = ("training", "runs", "guesses", "forecasts")
SOURCE = (
    Path(__file__),
    HERE / "MATCHED_EVIDENCE_PLAN.md",
    HERE / "linked/pairs.csv",
    P / "inputs.csv",
    HERE / "outside_fit.py",
    HERE / "linked_distance.py",
    HERE / "linked_fit.py",
    HERE.parent / "formulation.active.json",
)
EXPECTED = {"copd": (7, 2), "osteo": (3, 3), "alz": (5, 3)}[D]


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (
        a.METHODS["v17"] != "unified_v17"
        or a.N != 4096
        or a.SEEDS != (22, 251)
        or a.STEPS != (750, 1500, 3000)
    ):
        raise ValueError("Changed formulation")
    a.release.configuration()


def inputs():
    x = a.read(P / "inputs.csv")
    if (
        list(x)
        != ["id", "trial", "main", "visit", "label", "x", "unit", "locator", "source"]
        or not x.id.is_unique
        or not x.main.isin(["yes", "no"]).all()
        or not np.isfinite(x.x).all()
        or x.unit.nunique() != 1
        or not x.source.str.startswith("https://").all()
    ):
        raise ValueError("Need a complete query")
    primary = x[x.main == "yes"]
    if not primary.trial.is_unique or (len(x), len(primary)) != EXPECTED:
        raise ValueError("Different observations")
    return x


def training(arm):
    if arm not in ARMS:
        raise ValueError("Unknown analysis")
    t = a.panel()
    x = inputs()
    excluded = FAMILY[:1] if arm == "single" else FAMILY
    u = t.loc[~t.drug.isin(excluded), [*KEYS, "y"]].copy()
    if arm == "half":
        keys = a.order(u.key)
        u = u[u.key.isin(keys[: (len(keys) + 1) // 2])]
    if (
        set(u.trial) & set(x.trial)
        or u.key.nunique() < 3
        or set(u.drug) & set(excluded)
        or KEY in set(u.key)
        or u.empty
        or len(u) != u.trial.nunique()
    ):
        raise ValueError("Training overlap or insufficient variation")
    q = pd.DataFrame({"trial": x.id, "key": KEY, "drug": DRUG, "x": x.x.astype(float)})
    m = pd.concat([u, u.assign(x=-u.x, y=-u.y)], ignore_index=True)
    z, mu, sd, w = a.standardize(m)
    n = len(u)
    np.testing.assert_allclose(mu, 0, atol=1e-12)
    np.testing.assert_allclose(z[:n], -z[n:], atol=1e-12)
    np.testing.assert_allclose(w[:n], w[n:], rtol=0, atol=0)
    return u, q, m, z, sd, w


def controls(arm):
    u, q, m, _, _, _ = training(arm)

    def base(x):
        return a.simple(m, x)[["zero", "origin", "local"]]

    est = (base(q) - base(q.assign(x=-q.x))) / 2
    if D == "alz":
        est["identity"] = q.x
    return pd.concat([q[["trial", "x"]], est], axis=1).assign(
        within=q.x.abs() <= u.x.abs().max(), maximum=u.x.abs().max()
    )


def meta(arm, seed):
    if (arm, seed) not in JOBS:
        raise ValueError("Unexpected run")
    return {
        "arm": arm,
        "seed": seed,
        "release": a.release.WHEEL_SHA256,
        "source": {
            str(k.relative_to(HERE)) if k.is_relative_to(HERE) else k.name: s.digest(k)
            for k in SOURCE
        },
    }


def name(arm, seed, step=None):
    return f"{arm}-{seed}.json" if step is None else f"{arm}-{seed}-{step}.npz"


def train(path, arm, seed):
    if (
        path.resolve().is_relative_to(HERE.parents[2])
        or (path / name(arm, seed)).exists()
    ):
        raise ValueError("Need a separate new run")
    path.mkdir(parents=True, exist_ok=True)
    info = meta(arm, seed)
    _u, _q, _m, z, _sd, w = training(arm)
    batches = (
        a.batches(z, w, "v17", seed)
        if arm == "plain"
        else smooth.train_batches(
            z, w, "unpaired" if arm == "unpaired" else "smooth", seed
        )
    )
    info.update(status="ok", checkpoints=[])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = a.model(seed, "v17")
        for step in range(1, max(a.STEPS) + 1):
            try:
                net.step(next(batches))
                if step not in a.STEPS:
                    continue
                if net.completed_steps != step:
                    raise ValueError("Training interrupted")
                g = a.draw(net, seed)
                if g.shape != (4096, 2) or not np.isfinite(g).all():
                    raise FloatingPointError("No finite sample")
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                info.update(status=type(error).__name__, failed_at=step)
                break
            params = previous.archive(path / name(arm, seed, step), net)
            info["checkpoints"].append(
                {"step": step, "draws": a.digest(g.tobytes()), "params": params}
            )
            print(arm, seed, step, flush=True)
    s.store_json(path / name(arm, seed), info, False)
    print(arm, seed, info["status"], info.get("failed_at", ""), flush=True)


def read_fit(root, arm, seed):
    data = json.loads((root / name(arm, seed)).read_bytes())
    expected = meta(arm, seed)
    expected.update(status="ok", checkpoints=data["checkpoints"])
    end = data.get("failed_at", max(a.STEPS) + 1)
    if end <= max(a.STEPS):
        if (
            type(end) is not int
            or end < 1
            or data["status"]
            not in {"_LinAlgError", "LinAlgError", "FloatingPointError"}
        ):
            raise ValueError("Incorrect failure")
        expected.update(status=data["status"], failed_at=end)
    if expected != data or [x["step"] for x in data["checkpoints"]] != [
        i for i in a.STEPS if i < end
    ]:
        raise ValueError("Training history changed")
    return data


def restore(root, arm, seed, record):
    path = root / name(arm, seed, record["step"])
    if s.digest(path) != record["params"]:
        raise ValueError("Different generator")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = a.model(seed, "v17")
        with np.load(path, allow_pickle=False) as checkpoint:
            for prefix, block in (("G", net.G), ("prior", net.prior)):
                block.load_state_dict(
                    {
                        k: torch.from_numpy(checkpoint[prefix + "." + k])
                        if torch.is_tensor(v)
                        else json.loads(str(checkpoint[prefix + "." + k]))
                        for k, v in block.state_dict().items()
                    },
                    strict=True,
                )
        draw = a.draw(net, seed)
    if a.digest(draw.tobytes()) != record["draws"]:
        raise ValueError("Draws changed")
    return draw


def bundles(model, check):
    u0, q0, _, _, _, _ = training("smooth")
    training_rows = []
    scores = controls("smooth")
    guesses = []
    runs = []
    for arm in ARMS:
        u, q, _m, _z, sd, w = training(arm)
        if not q.equals(q0) or arm in ("plain", "unpaired") and not u.equals(u0):
            raise ValueError("Wrong inputs")
        for row, weight in zip(u.itertuples(), w[: len(u)], strict=True):
            training_rows.append(
                {
                    "arm": arm,
                    "trial": row.trial,
                    "key": row.key,
                    "drug": row.drug,
                    "weight": 2 * weight,
                }
            )
        if arm in ("half", "single"):
            for k, v in controls(arm).items():
                if k not in ("x", "trial"):
                    scores[arm + "_" + k] = v
        values = {}
        for seed in a.SEEDS:
            info = read_fit(model, arm, seed)
            runs.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "drugs": u.key.nunique(),
                    "trials": len(u),
                    "status": info["status"],
                    "failed_at": info.get("failed_at", ""),
                    "last": max([c["step"] for c in info["checkpoints"]], default=0),
                }
            )
            s.store_json(MODEL / name(arm, seed), info, check)
            for c in info["checkpoints"]:
                step = c["step"]
                sample = restore(model, arm, seed, c)
                file = name(arm, seed, step)
                if not check:
                    s.write(MODEL / file, (model / file).read_bytes(), False)
                elif model != MODEL and s.digest(MODEL / file) != c["params"]:
                    raise ValueError("Changed checkpoint")
                predictions = previous.predict(q, sample, sd)
                guesses.extend(
                    predictions.assign(arm=arm, seed=seed, step=step).to_dict("records")
                )
                values[seed, step] = predictions.pred
                scores[f"{arm}_{step}_{seed}"] = predictions.pred
        for step in a.STEPS:
            if all((seed, step) in values for seed in a.SEEDS):
                scores[f"{arm}_{step}"] = (
                    sum(values[seed, step] for seed in a.SEEDS) / 2
                )
    if not np.isfinite(scores.select_dtypes(include="number")).all().all():
        raise ValueError("Invalid numeric forecast")
    return training_rows, runs, guesses, scores.to_dict("records")


def proof():
    expected = set()
    for arm, seed in JOBS:
        info = read_fit(MODEL, arm, seed)
        expected.add(name(arm, seed))
        for c in info["checkpoints"]:
            file = name(arm, seed, c["step"])
            expected.add(file)
            if s.digest(MODEL / file) != c["params"]:
                raise ValueError("Corrupt generator")
    if expected != {p.name for p in MODEL.iterdir()}:
        raise ValueError("Unexpected files")
    return {
        "disease": D,
        "model": {
            k: s.digest(MODEL / k) for k in sorted(expected) if k.endswith(".json")
        },
        "data": {k: s.digest(P / (k + ".csv")) for k in FILES},
    }


def locked():
    s.store_json(LOCK, proof(), True)
    return a.read(P / "forecasts.csv")


def freeze(root, check):
    if not check and root.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Supply complete external runs")
    for file, rows in zip(FILES, bundles(root, check), strict=True):
        s.save(P / (file + ".csv"), rows, check)
    s.store_json(LOCK, proof(), check)
    print(D, len(locked()), "comparisons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", required=True, type=Path)
    cli.add_argument("--root", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fit", nargs="+", type=int)
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    setup()
    a.release.audit(args.wheel)
    if (args.write or args.fit) and not args.root:
        cli.error("Supply a folder for training")
    if args.fit:
        if len(set(args.fit)) != len(args.fit) or set(args.fit) - set(range(len(JOBS))):
            cli.error("Specify unique jobs")
        for i in args.fit:
            train(args.root, *JOBS[i])
    else:
        freeze(args.root or MODEL, not args.write)
