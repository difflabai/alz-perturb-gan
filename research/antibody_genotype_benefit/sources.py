"""Fetch and verify source documents for the two genotype comparisons."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def source(cache, name):
    entry = json.loads((HERE / "sources.json").read_text())[name]
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / name
    if not path.exists():
        with urlopen(entry["url"], timeout=50) as reply:
            content = reply.read()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Upstream document changed for {name}")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Local document changed for {name}")
    return path


def table(frame, filename, write, precision=10):
    path = HERE / filename
    content = frame.to_csv(
        index=False, float_format=f"%.{precision}g", lineterminator="\n"
    )
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Result differs for {filename}")
