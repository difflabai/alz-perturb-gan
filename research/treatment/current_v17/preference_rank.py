"""Rebuild each generator, save its proposals and freeze complete rankings before evaluation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_fit as h
    import preference_round as sb
require_local(h, sb)
s = h.s
f = h.f
r = h.r
D = h.D
K = s.SLOTS[D]
P = h.OUT
HERE = h.HERE
LOCK = P / "frozen.json"
MODEL = P / "models"
MODES = ("release", "precision")
TABLES = (*r.TABLES, "diversity", "opportunities")
SOURCES = (
    Path(__file__),
    HERE / "preference_fit.py",
    HERE / "preference_precision.py",
    HERE / "preference_round.py",
    P / "source.json",
    r.LOCK,
)


def restore(path, kind, seed, record):
    if s.digest(path) != record["params"]:
        raise ValueError("Changed weights")
    with torch.random.fork_rng(devices=[]):
        tr = h.seed_model(kind, seed)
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
        v = f.generate(tr, seed)
    if s.sha(v.tobytes()) != record["draws"]:
        raise ValueError("Saved model did not reproduce the original proposals")
    return v


def load(root, mode, obj, kind, seed, pairs, elite, write, ref=None):
    base = MODEL / mode
    source = root if root is not None else base
    meta = h.summary(obj, kind, seed, pairs, elite)
    tag = meta["scope"]
    name = f"{tag}-{seed}.json"
    raw = json.loads((source / name).read_bytes())
    if mode == "precision" and ref is not None:
        meta["diagnostic"] = r.precise.proof(mode)
        r.precise.compare(ref, raw)
    elif mode == "release" and ref is None:
        h.check_old(h.original(obj, kind, seed), raw)
    else:
        raise ValueError("Unknown version")
    end = raw.get("failed_at", h.STEPS[-1] + 1)
    if "failed_at" in raw:
        if (
            type(end) is not int
            or not 1 <= end <= h.STEPS[-1]
            or raw["status"]
            not in ("LinAlgError", "_LinAlgError", "FloatingPointError")
        ):
            raise ValueError("Unexpected training failure")
        meta.update(failed_at=end, status=raw["status"])
    else:
        meta["status"] = "ok"
    meta["records"] = raw["records"]
    if raw != meta or [a["step"] for a in raw["records"]] != [
        k for k in h.STEPS if k < end
    ]:
        raise ValueError("Wrong inputs, training schedule or metadata")
    samples = {}
    for a in raw["records"]:
        step = a["step"]
        file = f.name(tag, seed, step)
        samples[step] = restore(source / file, kind, seed, a)
        if write:
            s.write(base / file, (source / file).read_bytes(), False)
        elif source != base and s.digest(base / file) != a["params"]:
            raise ValueError("Different fit")
    s.store_json(base / name, raw, not write)
    return raw, samples


def diversity(tables, g, proposals, held):
    roster, x, _ = held
    v = f.unit(np.array([[float(a[k]) for k in s.FEATURES] for a in proposals]))
    if len(v) < 2:
        raise ValueError("Need two distinct proposal IDs")
    triangle = np.triu_indices(len(v), k=1)
    similarity = float(np.mean((v @ v.T)[triangle]))
    meta = dict(**g, valid=len(v), cosine=r.compact(similarity))
    selections = []
    if g["scope"] != "synthetic":
        for u, p in zip(v, proposals, strict=True):
            chosen = [roster[i]["parent"] for i, t in r.cut(x @ u, K) if t["picked"]]
            selections.append(chosen)
            tables["opportunities"].append(
                dict(
                    **g,
                    proposal=p["proposal"],
                    retained=p["retained"],
                    best_new=p["best_new"],
                    parents="|".join(chosen),
                )
            )
    tables["diversity"].append(
        dict(
            **meta,
            sets=len({tuple(sorted(k)) for k in selections}) if selections else "",
            leaders=len({k[0] for k in selections}) if selections else "",
            drugs=len({p for k in selections for p in k}) if selections else "",
        )
    )


def controls(obj, z, w, elite):
    scope = h.scope(obj)
    simple = r.simple(scope, z, w, elite)
    if scope == "without_generated":
        active = f.active(scope)
        simple["equal"] = f.unit(f.project(np.ones(16), scope))
        simple.update({s.FEATURES[i]: np.eye(16)[i] for i in active})
    if obj != "synthetic":
        simple["enrolled"] = None
    return simple


def run(obj, roots, tables, held, control, write):
    z, w, pairs, start, elite = h.inputs(obj)
    a, m, order = f.quality(z, w, start)
    tables["starts"].extend(
        dict(
            scope=obj,
            original=int(i + 1),
            rank=j + 1,
            elite=j < 24,
            agreement=r.compact(a[i]),
            margin=r.compact(m[i]),
            **r.vector(start[i]),
        )
        for j, i in enumerate(order)
    )
    tables["training_pairs"].extend(
        {"scope": obj, "source": d, "higher": i, "lower": j, "weight": r.compact(ww)}
        for (d, i, j), ww in zip(pairs, w, strict=True)
    )
    for method, v in controls(obj, z, w, elite).items():
        r.record(tables, r.group(obj, method), v, "", z, w, held, control)
    banks = defaultdict(dict)
    for kind in h.config(obj):
        refs = {}
        for mode in MODES:
            if mode == "precision" and not any(
                item["status"] in {"LinAlgError", "_LinAlgError"}
                for item in refs.values()
            ):
                continue
            method = kind + ("_precision" if mode == "precision" else "")
            for seed in f.SEEDS:
                receipt, samples = load(
                    roots[mode],
                    mode,
                    obj,
                    kind,
                    seed,
                    pairs,
                    elite,
                    write,
                    refs.get(seed),
                )
                if mode == "release":
                    refs[seed] = receipt
                tables["runs"].append(
                    {
                        "scope": obj,
                        "method": method,
                        "kind": kind,
                        "version": mode,
                        "seed": seed,
                        "examples": receipt["examples"],
                        "status": receipt["status"],
                        "failed_at": receipt.get("failed_at", ""),
                        "checkpoints": len(samples),
                    }
                )
                for step, bank in samples.items():
                    banks[method, step][seed] = bank
    for seed in f.SEEDS:
        for method, bank in r.alternatives(seed, elite).items():
            banks[method, ""][seed] = bank
    for (method, step), draw in banks.items():
        choices = defaultdict(dict)
        for seed, raw in draw.items():
            offers, proposals, stats = r.pick(z, w, elite, raw, h.scope(obj))
            group = r.group(obj, method, seed, step)
            diversity(tables, group, proposals, held)
            for p in proposals:
                tables["proposals"].append(dict(**group, **stats, **p))
            for suffix, chosen in offers.items():
                key = method + suffix
                choices[key][seed] = chosen
                r.record(
                    tables, r.group(obj, key, seed, step), *chosen, z, w, held, control
                )
        for key, picks in choices.items():
            pooled = r.best_two(picks)
            if pooled is not None:
                r.record(
                    tables,
                    r.group(obj, key, "both", step),
                    *pooled,
                    z,
                    w,
                    held,
                    control,
                )


def historical(predictions):
    def collect(data, scope):
        old = scope == "both"
        grouped = defaultdict(list)
        for a in data:
            if a["scope"] != scope:
                continue
            method = a["method"]
            if old:
                method = {
                    "release": "alz",
                    "release_only": "alz_only",
                    "precision": "alz_precision",
                    "precision_only": "alz_precision_only",
                }.get(method, method)
            if method not in {
                *sb.CONTROLS,
                "alz",
                "alz_only",
                "random_only",
                "local_only",
                "alz_precision",
                "alz_precision_only",
            } or str(a["step"]) not in {"", *map(str, h.STEPS)}:
                continue
            grouped[method, str(a["run"]), str(a["step"])].append(
                tuple(str(v) for k, v in a.items() if k not in r.KEYS)
            )
        return grouped

    before = collect(s.read(r.P / "predictions.csv"), "both")
    current = collect(predictions, "original")
    if (
        any(before[k] != v for k, v in current.items())
        or set(before) - set(current)
        and any(
            not k[0].startswith("alz_precision") for k in set(before) - set(current)
        )
    ):
        raise ValueError("Original ranks did not reproduce")


def inventory(runs):
    hashes = {}
    for mode in MODES:
        base = MODEL / mode
        files = set()
        for row in runs:
            if row["version"] != mode:
                continue
            tag = row["scope"] + "-" + row["kind"]
            seed = row["seed"]
            name = f"{tag}-{seed}.json"
            log = json.loads((base / name).read_bytes())
            files.add(name)
            if (log["scope"], str(log["seed"]), len(log["records"])) != (
                tag,
                str(seed),
                int(row["checkpoints"]),
            ):
                raise ValueError("Wrong training run")
            for a in log["records"]:
                file = f.name(tag, seed, a["step"])
                if s.digest(base / file) != a["params"]:
                    raise ValueError("Corrupt checkpoint")
                files.add(file)
        if files != ({v.name for v in base.iterdir()} if base.exists() else set()):
            raise ValueError("Wrong files")
        hashes[mode] = r.coordinates(sorted(base.glob("*.json")))
    return hashes


def receipt(runs):
    return {
        "held": D,
        "inputs": r.coordinates(SOURCES),
        "lists": r.coordinates([P / (t + ".csv") for t in TABLES]),
        "checkpoints": inventory(runs),
        "release": f.active_release.WHEEL_SHA256,
        "diagnostic": r.precise.proof("precision"),
    }


def locked():
    h.setup()
    s.store_json(LOCK, receipt(s.read(P / "runs.csv")), True)
    pred = s.read(P / "predictions.csv")
    historical(pred)
    sb.register(pred, True)
    return pred


def freeze(roots, shared, write=False):
    h.setup()
    t, _ = s.locked()
    held = f.make_blocks(t)[D]
    control = r.synth_inputs()
    tables = {k: [] for k in TABLES}
    for obj in h.OBJECTIVES:
        run(obj, shared if obj == "synthetic" else roots, tables, held, control, write)
        print(D, obj, len(tables["preferences"]), "choices", flush=True)
    historical(tables["predictions"])
    for k, values in tables.items():
        s.save(P / (k + ".csv"), values, not write)
    sb.register(tables["predictions"], not write)
    s.store_json(LOCK, receipt(tables["runs"]), not write)
    locked()
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--models", type=Path, nargs=2, metavar=("RELEASE", "PRECISION"))
    cli.add_argument(
        "--synthetic", type=Path, nargs=2, metavar=("RELEASE", "PRECISION")
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.write and not args.models or args.synthetic and not args.models:
        cli.error("Supply training folders")
    f.active_release.audit(args.wheel)

    def folders(path):
        if path and (
            path[0].resolve() == path[1].resolve()
            or any(k.resolve().is_relative_to(HERE.parents[2]) for k in path)
        ):
            cli.error("Use separate, external folders")
        return dict(zip(MODES, path or (None, None), strict=True))

    freeze(folders(args.models), folders(args.synthetic or args.models), args.write)
