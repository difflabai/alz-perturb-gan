"""Verify the released source and separate comparator outcomes from active baselines."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from records import FILE, HIGH, N, SHA, URL, decode

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / ".inputs"
FEATURES = ["baseline", "companion"]


def participants():
    cache = Path(
        os.environ.get(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache/difflab-participant-outcomes",
        )
    )
    path = cache / FILE
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(
            Request(URL, headers={"User-Agent": "study-reproduction"}), timeout=90
        ) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA:
            raise ValueError("Public trial file differs from the frozen source")
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Trial source checksum mismatch")
    data = decode(path)
    if (
        data.key.isna().any()
        or data.key.duplicated().any()
        or data.arm.value_counts().to_dict() != dict(enumerate(N))
    ):
        raise ValueError("Arm counts or participant identifiers differ from the study")
    for field in ["baseline", "outcome"]:
        if not data[field].dropna().between(0, HIGH).all():
            raise ValueError(f"Invalid symptom scale in {field}")
    data["key"] = data.key.astype(str)
    return data.sort_values("key")


def main():
    d = participants()
    train = d.loc[d.arm.eq(0), ["key", *FEATURES, "outcome"]].dropna(
        subset=["baseline", "outcome"]
    )
    query = d.loc[d.arm.eq(1), ["key", *FEATURES]].dropna(subset=["baseline"])
    INPUTS.mkdir(exist_ok=True)
    for name, table in [("reference", train), ("query", query)]:
        table.to_csv(INPUTS / (name + ".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
