"""Immutable sources and archived prediction checks."""

import hashlib
from pathlib import Path


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def verify_inputs():
    for line in Path("TRAINING.sha256").read_text().splitlines():
        h, f = line.split()
        if digest(f) != h:
            raise ValueError("Training source changed " + f)


def verify_freeze():
    import json

    verify_inputs()
    registration = json.loads(Path("freeze.json").read_text())
    for name, h in registration["hashes"].items():
        if digest(name) != h:
            raise ValueError("Locked file changed " + name)
    return registration


def testid(r):
    return "|".join(
        [
            r["key"],
            r["source"],
            format(float(r["level"]), ".15g"),
            format(float(r["prism_level"]), ".15g"),
        ]
    )
