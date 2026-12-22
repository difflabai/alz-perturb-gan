"""Rerun a failed search with v21's precision safeguard applied to v17."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from iteration_scope import local_imports, require_local

with local_imports():
    import rank_transfer_patch as patch
require_local(patch)

UPSTREAM = "9c9a921a7fc020174b9a49524e2d2862ef46d862"
VERSIONS = {"precision": "release", "combined": "spacing"}
HASHES = {
    "precision": "31f70966f16cb0013fe895fa59e4d787a12bdaebba6cace52e99c4242973fbe0",
    "combined": "e92e5ffcfee233d6598286fa50c1e286c7ee35e185eee61f6f53e6f94be1128c",
}


def replacement(raw, reference, mode):
    def grab(data, first, last):
        begin = data.index(first)
        return data[begin : data.index(last, begin)]

    name = b"def _whitened_burg_pullback_v17("
    helper = grab(
        reference, b"def _burg_gram_cholesky", b"def _whitened_burg_pullback_v21"
    )
    a, b = b"        rank = min(dim_x, dim_z)\n", b"    scale = math.sqrt(float(dim_z))"
    changed = raw.replace(name, helper + name).replace(
        grab(raw, a, b), grab(reference, a, b)
    )
    if sha256(changed).hexdigest() != HASHES["precision"]:
        raise ValueError("Wrong precision fix")
    if mode == "combined":
        patch.patch(raw)
        changed = changed.replace(patch.BEFORE, patch.AFTER)
    if sha256(changed).hexdigest() != HASHES[mode]:
        raise ValueError("Wrong combined file")
    return changed


def prepare(wheel, root, mode, create):
    cfg = patch.active_release.configuration()
    if sha256(wheel.read_bytes()).hexdigest() != cfg["wheel_sha256"]:
        raise ValueError("Original wheel required")
    if (
        root.resolve().is_relative_to(Path(__file__).resolve().parents[3])
        or "particlegan" in sys.modules
    ):
        raise ValueError("Use a fresh process and an external directory")
    if create:
        root.mkdir(parents=True, exist_ok=False)
    with ZipFile(wheel) as z:
        names = [
            n for n in z.namelist() if n.endswith(".py") and ".dist-info/" not in n
        ]
        if len(names) != 280 or patch.MODULE not in names:
            raise ValueError("Check files")
        for n in names:
            p = root / n
            s = z.read(n)
            if n == patch.MODULE:
                s = replacement(s, z.read(n.replace("v17", "v21")), mode)
            if create:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(s)
            if p.read_bytes() != s:
                raise ValueError("Changed " + n)
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != set(
        names
    ):
        raise ValueError("Changed directory")


def proof(mode):
    return {
        "upstream": UPSTREAM,
        "base": VERSIONS[mode],
        "spacing": patch.PATCH if mode == "combined" else None,
        "published": patch.active_release.WHEEL_SHA256,
        "changed": {patch.MODULE: HASHES[mode]},
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def compare(original, new):
    for field in ("scope", "seed", "source", "examples", "pairs"):
        if original[field] != new[field]:
            raise ValueError("Different training run")
    old = original["records"]
    if any(
        r["draws"] != s["draws"] or r["params"] != s["params"] or r["step"] != s["step"]
        for r, s in zip(old, new["records"])
    ) or len(old) > len(new["records"]):
        raise ValueError("Changed before failure")
    if original["status"] == "ok" and new["status"] != "ok":
        raise ValueError("Lost a working control")


def rerun(f, mode, parent, models, jobs):
    f.setup()
    if parent.resolve() == models.resolve() or models.resolve().is_relative_to(
        Path(__file__).resolve().parents[3]
    ):
        raise ValueError("Use a separate external output directory")
    for i in jobs:
        scope, seed = f.jobs()[i]
        name = f"{scope}-{seed}.json"
        orig = json.loads((parent / name).read_bytes())
        if orig.get("diagnostic") != (
            patch.proof() if mode == "combined" else None
        ) or orig["status"] not in {"ok", "LinAlgError", "_LinAlgError"}:
            raise ValueError("Wrong run")
        if (models / name).exists():
            raise ValueError("Already present " + name)
        f.train(models, scope, seed)
        path = models / name
        receipt = json.loads(path.read_bytes())
        compare(orig, receipt)
        receipt["diagnostic"] = proof(mode)
        f.src.store_json(path, receipt, False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=VERSIONS)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--rerun", nargs=2, metavar=("ORIGINAL", "DIAGNOSTIC"), type=Path)
    cli.add_argument("--index", nargs="+", type=int)
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    prepare(args.wheel, args.root, args.mode, args.prepare)
    if args.rerun is not None:
        sys.path.insert(0, str(args.root.resolve()))
        with local_imports():
            import rank_transfer_fit as f
        require_local(f)
        from particlegan._unified_v17 import prior

        if Path(prior.__file__).resolve() != (args.root / patch.MODULE).resolve():
            raise ValueError("Wrong import path")
        indices = args.index
        if not indices:
            indices = [
                i
                for i, (scope, seed) in enumerate(f.jobs())
                if json.loads((args.rerun[0] / f"{scope}-{seed}.json").read_bytes())[
                    "status"
                ]
                != "ok"
            ]
            indices = sorted(
                {
                    index
                    for i in [0, 12, *indices]
                    for index in (i // 2 * 2, i // 2 * 2 + 1)
                }
            )
        if len(set(indices)) != len(indices) or set(indices) - set(
            range(len(f.jobs()))
        ):
            cli.error("Unknown or repeated job")
        rerun(f, args.mode, *args.rerun, indices)
