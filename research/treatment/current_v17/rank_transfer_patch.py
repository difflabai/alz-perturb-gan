"""Compare one unreleased distance calculation against 0.19.1 in isolation."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release
require_local(active_release)

PATCH = "1d27e97dc5128a29496b8845aaaa56909bc866e3"
MODULE = "particlegan/_unified_v17/prior.py"
EXPECTED = "a0bae7658edd275e7c55914c6762f4d6ee454e6ca1abc7b5e33a623f2e9a02cb"
BEFORE = b"                d_cc0 = torch.cdist(self.proto_c, self.proto_c)"
AFTER = b"""                # A GEMM roundoff residue between exact duplicates can become
                # the median positive distance, or erase a real small gap.
                # Use coordinate differences once, on the bounded initial bank.
                d_cc0 = torch.cdist(
                    self.proto_c, self.proto_c, compute_mode="donot_use_mm_for_euclid_dist"
                )"""


def patch(data):
    if data.count(BEFORE) != 1:
        raise ValueError("Unexpected distance operation")
    result = data.replace(BEFORE, AFTER)
    if sha256(result).hexdigest() != EXPECTED:
        raise ValueError("Does not match upstream PR")
    return result


def verify(wheel, root, prepare=False):
    cfg = active_release.configuration()
    if sha256(wheel.read_bytes()).hexdigest() != cfg["wheel_sha256"]:
        raise ValueError("Use the published 0.19.1 wheel")
    if "particlegan" in sys.modules or root.resolve().is_relative_to(
        Path(__file__).resolve().parents[3]
    ):
        raise ValueError(
            "Use a fresh process and a separate package directory outside this project"
        )
    if prepare:
        root.mkdir(parents=True, exist_ok=False)
    with ZipFile(wheel) as archive:
        names = [
            n
            for n in archive.namelist()
            if n.endswith(".py") and ".dist-info/" not in n
        ]
        if len(names) != 280 or len(set(names)) != len(names) or MODULE not in names:
            raise ValueError("Check package")
        for n in names:
            dest = root / n
            raw = archive.read(n)
            if n == MODULE:
                raw = patch(raw)
            if prepare:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
            if dest.read_bytes() != raw:
                raise ValueError("Check " + n)
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != set(
        names
    ):
        raise ValueError("Use an empty working directory")
    print("Verified 0.19.1 plus the v17 distance fix from", PATCH, flush=True)


def proof():
    return {
        "upstream": PATCH,
        "published": active_release.WHEEL_SHA256,
        "changed": {MODULE: EXPECTED},
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--models", type=Path)
    cli.add_argument("--index", nargs="+", type=int, default=list(range(14)))
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    verify(args.wheel, args.root, args.prepare)
    if args.models is not None:
        if args.models.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
            cli.error("Use an external model directory")
        sys.path.insert(0, str(args.root.resolve()))
        with local_imports():
            import rank_transfer_fit as f
        require_local(f)
        from particlegan._unified_v17 import prior

        if Path(prior.__file__).resolve() != (args.root / MODULE).resolve():
            raise ValueError("Wrong import path")
        f.setup()
        if len(args.index) != len(set(args.index)) or set(args.index) - set(
            range(len(f.jobs()))
        ):
            cli.error("Unknown or duplicate run")
        for i in args.index:
            scope, seed = f.jobs()[i]
            f.train(args.models, scope, seed)
            path = args.models / f"{scope}-{seed}.json"
            receipt = json.loads(path.read_bytes())
            receipt["diagnostic"] = proof()
            f.src.store_json(path, receipt, False)
