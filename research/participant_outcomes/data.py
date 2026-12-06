"""Fetch the published participant file and assign outcome-blind study folds."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np

from cohort import FILENAME, SHA256, URL, read_participants


def trial_file():
    cache = Path(
        os.environ.get(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache" / "difflab-participant-outcomes",
        )
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / FILENAME
    if not path.exists():
        req = Request(URL, headers={"User-Agent": "difflab-research-reproduction"})
        with urlopen(req, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("download does not match the published source checksum")
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(content)
        os.replace(temp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("source checksum mismatch")
    return path


def participants():
    df = read_participants(trial_file())
    if df.index.isna().any() or not df.index.is_unique:
        raise ValueError("requires one row per participant")
    hashes = [
        hashlib.sha256(f"participant-v17-20261205/{int(i)}".encode()).hexdigest()
        for i in df.index
    ]
    df = df.assign(key=hashes).sort_values("key").reset_index(drop=True)
    df["fold"] = np.arange(len(df)) % 5
    return df
