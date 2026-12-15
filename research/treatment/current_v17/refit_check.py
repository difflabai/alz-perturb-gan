"""Compare fresh ALZ Unified v17 fits with the committed training states."""

import argparse
import csv
import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np
import torch

from refit_inputs import ROOT, restore
from v17 import SEEDS, SPEC_HASH, STEPS, VERSION, configuration, fit, replay

KINDS = ("fit", "independent", "weights")


def archive(group, kind, name, seed):
    if kind == "weights":
        if group != "current_v17" or not (ROOT / "weights").is_dir():
            raise ValueError("Expected lung comparator")
        return ROOT / "weights" / f"{name}-primary-{seed}.npz"
    return ROOT / group / kind / f"{name}-{seed}.npz"


def run(space, kind, seed):
    if kind == "fit":
        values = fit(space, seed)
        replay(values)
    elif kind == "independent":
        from independent import fit as separate
        from independent import replay as check

        values = separate(space, seed, "separate")
        values.update(
            training_sha256=np.array(space.signature()),
            spec_sha256=np.array(SPEC_HASH),
            release=np.array(VERSION),
            seed=np.array(seed),
            updates=np.array(STEPS[-1] // 2),
        )
        check(values, space, seed)
    elif kind == "weights":
        from refit import replay_control, train

        values = train(space, seed)
        replay_control(values, seed, space.signature())
    else:
        raise ValueError(kind)
    return values


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(original, fresh, baseline=ROOT):
    with (
        np.load(original, allow_pickle=False) as old,
        np.load(fresh, allow_pickle=False) as new,
    ):
        if set(old.files) != set(new.files):
            raise ValueError("State fields disagree")
        if old["release"].item() != "0.18.0" or new["release"].item() != VERSION:
            raise ValueError("Training release")
        different = []
        for k in sorted(old.files):
            if k == "release":
                continue
            a, b = old[k], new[k]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                different.append(k)
        result = {
            "reference": str(original.relative_to(baseline)),
            "sha256": digest(original),
            "retrained_sha256": digest(fresh),
            "reference_release": old["release"].item(),
            "retrained_release": new["release"].item(),
            "fields_checked": len(old.files) - 1,
            "changed_fields": "|".join(different),
        }
        for step in STEPS:
            name = f"support_{step}"
            m = np.max(np.abs(old[name].astype(float) - new[name]))
            if not np.isfinite(m):
                raise ValueError("Nonfinite output")
            result[f"max_diff_{step}"] = m
        return result


def rebuild(cache, group, kind, name, seed, baseline=ROOT):
    t0 = time.monotonic()
    from_file = cache / group / "splits" / (name + ".npz")
    original = baseline / archive(group, kind, name, seed).relative_to(ROOT)
    with np.load(from_file, allow_pickle=False) as data:
        space = restore(data)
    space.validate()
    with np.load(original, allow_pickle=False) as old:
        sig = "space_sha256" if kind == "weights" else "training_sha256"
        if (
            seed != old["seed"].item()
            or space.name != name
            or old[sig].item() != space.signature()
        ):
            raise ValueError("Fold mismatch")
    result = cache / group / "refits" / kind / original.name
    result.parent.mkdir(parents=True, exist_ok=True)
    if not result.is_file():
        values = run(space, kind, seed)
        tmp = result.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **values)
        tmp.replace(result)
    row = compare(original, result, baseline)
    print(
        row["reference"],
        row["changed_fields"] or "identical",
        row["max_diff_3000"],
        round(time.monotonic() - t0, 1),
        flush=True,
    )
    if row["changed_fields"]:
        raise ValueError("Changed outputs, retain the original and review")


def records(root):
    for group in sorted(
        p.parent
        for p in root.rglob("independent")
        if p.is_dir() and (p.parent / "fit").is_dir()
    ):
        for kind in KINDS:
            folder = group / kind
            if kind == "weights":
                if group.name != "current_v17":
                    continue
                folder = root / kind
            for original in sorted(folder.glob("*.npz")):
                yield group.relative_to(root), kind, original.relative_to(root)


def report(cache, baseline=ROOT, installed=False, check=False):
    results = []
    manifest = list(records(baseline))
    if manifest != list(records(ROOT)):
        raise ValueError("Changed set of fits")
    for group, kind, rel in manifest:
        fresh = ROOT / rel if installed else cache / group / "refits" / kind / rel.name
        results.append(compare(baseline / rel, fresh, baseline))
    if not results or any(r["changed_fields"] for r in results):
        raise ValueError("Incomplete parity")
    out = Path(__file__).parent / "refit_check.csv"
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    content = f.getvalue().encode()
    if check:
        if content != out.read_bytes():
            raise ValueError("Rebuilt audit differs")
    else:
        out.write_bytes(content)
    print(len(results), "fits equivalent")


def all_fits(cache, baseline):
    for group, kind, rel in records(baseline):
        name, suffix = rel.stem.rsplit("-", 1)
        if kind == "weights":
            name = name.removesuffix("-primary")
        rebuild(cache, str(group), kind, name, int(suffix), baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=ROOT, help="Original research/treatment folder"
    )
    parser.add_argument("cache", type=Path)
    cmd = parser.add_subparsers(dest="mode", required=True)
    fit_once = cmd.add_parser("fit")
    fit_once.add_argument("group")
    fit_once.add_argument("kind", choices=KINDS)
    fit_once.add_argument("name")
    fit_once.add_argument("seed", type=int, choices=SEEDS)
    cmd.add_parser("all")
    audit = cmd.add_parser("report")
    audit.add_argument("--installed", action="store_true")
    audit.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    configuration()
    if os.environ.get("MKL_CBWR"):
        parser.error("Use the original CPU math settings for profile refits")
    if args.mode == "report":
        report(args.cache, args.baseline, args.installed, args.check)
    elif args.mode == "all":
        all_fits(args.cache, args.baseline)
    else:
        rebuild(args.cache, args.group, args.kind, args.name, args.seed, args.baseline)
