"""Rebuild the archived ALZ v17 models on the current wheel without replacing them."""

import argparse
import csv
import hashlib
import io
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import active_release as active
import active_train
import balance
import independent
import refit_check as previous
import refit_inputs
import v17

HERE = v17.HERE
ROOT = HERE.parent
OUTPUT = HERE / "active_refits.csv"


def tasks():
    with (HERE / "refit_check.csv").open() as f:
        earlier = {row["reference"]: row for row in csv.DictReader(f)}
    seen = set()
    for group, kind, rel in previous.records(ROOT):
        src = ROOT / rel
        if str(rel) in seen:
            raise ValueError("Duplicate model")
        seen.add(str(rel))
        item = earlier[str(rel)]
        if (
            previous.digest(src) != item["retrained_sha256"]
            or item["retrained_release"] != active.TRAINED
        ):
            raise ValueError("Changed archive")
        with np.load(src, allow_pickle=False) as model:
            seed = int(model["seed"])
            name = src.stem.removesuffix("-" + str(seed))
            if kind == "weights":
                name = name.removesuffix("-primary")
            if (
                previous.archive(str(group), kind, name, seed) != src
                or seed not in v17.SEEDS
                or model["release"].item() != active.TRAINED
            ):
                raise ValueError("Wrong family or seed")
            if len(model.files) != int(item["fields_checked"]) + 1:
                raise ValueError("Changed checkpoint fields")
        yield group, kind, name, seed, rel
    if set(earlier) != seen or not seen:
        raise ValueError("Incomplete v17 model collection")


def serialize(fit):
    buf = io.BytesIO()
    np.savez_compressed(buf, **fit)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def rebuild(space, kind, seed):
    # Legacy functions use module constants when *writing* provenance. Bind
    # their writers to the actual package. Never change distribution metadata,
    # relabel a saved checkpoint, or edit the training code on disk.
    active.configuration()
    modules = [v17, previous, independent]
    if kind == "weights":
        import refit

        modules.append(refit)
    with ExitStack() as context:
        for m in modules:
            if m.VERSION != active.TRAINED:
                raise ValueError("Unknown training archive")
            context.enter_context(patch.object(m, "VERSION", active.RELEASE))
        for m in (v17, previous, independent, balance):
            context.enter_context(
                patch.object(m, "configuration", active.configuration)
            )
        context.enter_context(patch.object(v17, "WHEEL_SHA256", active.WHEEL_SHA256))
        new = previous.run(space, kind, seed)
    if new["release"].item() != active.RELEASE:
        raise ValueError("Incorrect new provenance")
    return new


def compare(old, new):
    if (
        set(old.files) != set(new)
        or old["release"].item() != active.TRAINED
        or new["release"].item() != active.RELEASE
    ):
        raise ValueError("Unexpected refit")
    for k in sorted(new):
        if k == "release":
            continue
        a, b = old[k], new[k]
        if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
            raise ValueError(f"Refit changed {k}")
    for n in v17.STEPS:
        if not np.isfinite(new[f"support_{n}"]).all():
            raise ValueError("Invalid draws")
    return {
        "fields": len(new) - 1,
        "identical_supports": len(v17.STEPS),
        "refit_sha256": serialize(new),
    }


def record(rel, old, fresh):
    return dict(
        reference=str(rel),
        reference_release=active.TRAINED,
        reference_sha256=previous.digest(ROOT / rel),
        runtime=active.RELEASE,
        wheel=active.WHEEL_SHA256,
        **compare(old, fresh),
    )


def expected(task):
    *_, rel = task
    with np.load(ROOT / rel, allow_pickle=False) as a:
        # Compute the expected digest for equality only. The CLI still requires
        # a separate result from the actual training command for each fit.
        return record(
            rel,
            a,
            {k: a[k] if k != "release" else np.array(active.RELEASE) for k in a.files},
        )


def one(task, cache):
    group, kind, name, seed, rel = task
    with np.load(
        cache / group / "splits" / (name + ".npz"), allow_pickle=False
    ) as archive:
        space = refit_inputs.restore(archive)
    space.validate()
    with np.load(ROOT / rel, allow_pickle=False) as a:
        sig = "space_sha256" if kind == "weights" else "training_sha256"
        if (
            space.name != name
            or space.signature() != a[sig].item()
            or a["seed"].item() != seed
        ):
            raise ValueError("Wrong training split")
        result = record(rel, a, rebuild(space, kind, seed))
    if result != expected(task):
        raise ValueError("Release comparison digest changed")
    return result


def report(cache, jobs, check):
    rows = []
    for i, t in enumerate(jobs):
        r = expected(t)
        if cache is not None:
            data = json.loads((cache / "refits191" / f"{i}.json").read_text())
            if data != r:
                raise ValueError("Unexpected refit result")
            r = data
        rows.append(r)
    dest = io.StringIO(newline="")
    writer = csv.DictWriter(dest, fieldnames=sorted(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        if OUTPUT.read_bytes() != dest.getvalue().encode():
            raise ValueError("Different audit")
    else:
        if cache is None:
            raise ValueError("Training results are required")
        OUTPUT.write_text(dest.getvalue())
    print(
        len(rows),
        "fits",
        sum(row["fields"] for row in rows),
        "equal fields, reference",
        active.TRAINED,
        "runtime",
        active.RELEASE,
    )


def run(args):
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    active.configuration()
    cache = active_train.private(args.cache) if args.cache else None
    if args.prepare:
        group, source = args.prepare
        folders = {str(q[0]) for q in tasks()}
        if not cache or group not in folders:
            raise ValueError("Specify the cache and a registered group")
        with patch.object(refit_inputs, "configuration", active.configuration):
            refit_inputs.prepare(group, Path(source), cache / group / "splits")
        return
    jobs = list(tasks())
    if args.report:
        report(cache, jobs, args.check)
        return
    idx, total = args.shard
    if not cache or not 0 <= idx < total <= len(jobs):
        raise ValueError("Check private cache and shard")
    for i in range(idx, len(jobs), total):
        out = cache / "refits191" / f"{i}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        result = one(jobs[i], cache)
        data = json.dumps(result, sort_keys=True) + "\n"
        if args.check and out.read_text() != data:
            raise ValueError("Rebuilt fit differs")
        if not args.check:
            out.write_text(data)
        print(i, result["reference"], "matched", result["fields"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", nargs=2, metavar=("GROUP", "SOURCE"))
    group.add_argument("--shard", nargs=2, metavar=("INDEX", "COUNT"), type=int)
    group.add_argument("--report", action="store_true")
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args())
