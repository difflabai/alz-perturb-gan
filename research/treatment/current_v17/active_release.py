"""Active PyPI runtime and a separate, immutable training record for each generator."""

import hashlib
import json
from importlib import metadata
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RELEASE = "0.19.1"
WHEEL_SHA256 = "b1857b98dd0f803539a25109605247c46ac63900634ab332b5eb98831839242c"
TRAINED = "0.19.0"
TRAINED_WHEEL = "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"
SOURCE = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"
ARCHIVED = "f2e1824e94606c0b5513b7237195122d3c7f5ef6a2b79433ff33d31cf2f1b5c7"


def configuration(root=HERE.parent):
    """Require exactly the archived ALZ settings on the active release."""
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    raw = (root / "formulation.source.json").read_bytes()
    archive = (root / "formulation.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != SOURCE
        or hashlib.sha256(archive).hexdigest() != ARCHIVED
    ):
        raise ValueError("Archived formulation changed")
    cfg = json.loads(raw)
    cfg.update(release=TRAINED, wheel_sha256=TRAINED_WHEEL)
    if cfg != json.loads(archive):
        raise ValueError("Different training recipe")
    cfg.update(release=RELEASE, wheel_sha256=WHEEL_SHA256)
    if (root / "formulation.active.json").read_bytes() != (
        json.dumps(cfg, indent=2) + "\n"
    ).encode():
        raise ValueError("Active ALZ formulation or wheel changed")
    if metadata.version("particlegan") != RELEASE:
        raise RuntimeError(
            f"Install ParticleGAN {RELEASE} from research/treatment/requirements.txt"
        )
    return cfg


def published(data):
    if data["info"]["version"] != RELEASE:
        raise ValueError(
            f"Latest PyPI release is {data['info']['version']}. Recheck release and formulation."
        )
    live = [
        r for r in data["urls"] if r["packagetype"] == "bdist_wheel" and not r["yanked"]
    ]
    if len(live) != 1 or live[0]["digests"]["sha256"] != WHEEL_SHA256:
        raise ValueError("Published wheel digest or availability changed")
    return RELEASE


def current():
    with urlopen("https://pypi.org/pypi/particlegan/json", timeout=25) as response:
        print("Latest release on PyPI", published(json.load(response)))


def audit(wheel):
    """Check every installed Python module against the actual release archive."""
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise ValueError("Wheel hash mismatch")
    configuration()
    import particlegan

    dist = metadata.distribution("particlegan")
    root = Path(particlegan.__file__).resolve().parents[1]
    if Path(dist.locate_file("particlegan")).resolve() != root / "particlegan":
        raise ValueError("Unexpected ParticleGAN import path")
    with ZipFile(wheel) as z:
        parts = [
            x for x in z.namelist() if x.endswith(".py") and ".dist-info/" not in x
        ]
        installed = {
            f.relative_to(root).as_posix()
            for folder in {name.split("/")[0] for name in parts}
            for f in (root / folder).rglob("*.py")
        }
        if not parts or installed != set(parts) or len(set(parts)) != len(parts):
            raise ValueError("Wrong set of ParticleGAN files")
        for name in parts:
            if z.read(name) != (root / name).read_bytes():
                raise ValueError("Changed ParticleGAN module " + name)
    print("ParticleGAN", RELEASE, len(parts), "Python files match the published wheel")
    return len(parts)


def compare(before, after):
    """Prove which executable sources could have changed from the training release."""
    if hashlib.sha256(before.read_bytes()).hexdigest() != TRAINED_WHEEL:
        raise ValueError("Wrong original wheel")
    count = audit(after)
    with ZipFile(before) as a, ZipFile(after) as b:

        def modules(z):
            return {
                name
                for name in z.namelist()
                if name.endswith(".py") and ".dist-info/" not in name
            }

        names = modules(a)
        if names != modules(b) or len(names) != count:
            raise ValueError("Different module lists")
        changed = {
            name: hashlib.sha256(b.read(name)).hexdigest()
            for name in names
            if a.read(name) != b.read(name)
        }
        if changed != {
            "particlegan/_unified_v21/prior.py": "8094d97fb8dadeee90f37d13dc7556b2d45af1d9a1aaacd84b64b9884c6a2c6c"
        }:
            raise ValueError("Re-evaluate package changes")
    print(
        "Same source files",
        len(names) - len(changed),
        "of",
        len(names),
        "changed",
        *changed,
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("--before", type=Path)
    cli.add_argument("--latest", action="store_true")
    args = cli.parse_args()
    if args.latest:
        current()
    if args.before:
        compare(args.before, args.wheel)
    else:
        audit(args.wheel)
