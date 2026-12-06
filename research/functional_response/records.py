"""Load the checksummed public trial file and isolate comparator training records."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
from cohort import CONTROL, FILENAME, SHA256, URL, load


def participants():
    cache = Path(
        os.environ.get(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache/difflab-participant-outcomes",
        )
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / FILENAME
    if not path.exists():
        with urlopen(
            Request(URL, headers={"User-Agent": "study-reproduction"}), timeout=90
        ) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Download differs from the trial file")
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(content)
        os.replace(temp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Trial file checksum mismatch")
    data = load(path).sort_index()
    if not data.index.is_unique or data.index.hasnans or data.arm.isna().any():
        raise ValueError("Invalid participant key or assignment")
    return data


def development(data):
    controls = data.loc[data.arm == CONTROL, ["baseline", "margin"]].dropna()
    x, y = (controls[col].to_numpy(dtype=float) for col in ["baseline", "margin"])
    cut = float(np.median(x))
    labels = (x > cut).astype(int)
    if (
        min(np.bincount(labels, minlength=2)) < 2
        or not np.isfinite(y).all()
        or y.std() <= 0
    ):
        raise ValueError(
            "Insufficient comparator observations for both baseline strata"
        )
    return controls, y, labels, cut
