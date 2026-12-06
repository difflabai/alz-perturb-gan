"""Read the attributed public records. The input step projects out external outcomes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from study import read_source, read_target

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "design.json").read_text())


def fetch(info):
    directory = Path(
        os.environ.get(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache/difflab-participant-outcomes",
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / info["filename"]
    if not path.is_file():
        with urlopen(
            Request(info["url"], headers={"User-Agent": "difflab-trial-replay"}),
            timeout=60,
        ) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise ValueError("Unexpected source checksum")
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            stream.write(content)
        os.replace(stream.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Unexpected source checksum for {path.name}")
    return path


def keyed(data, label):
    if (
        data.index.has_duplicates
        or data.index.hasnans
        or len(data) != DESIGN[label]["rows"]
    ):
        raise ValueError("Unexpected participant identifiers or population")
    data = data.copy()
    data.index = [
        hashlib.sha256(f"functional-transport/{label}/{i}".encode()).hexdigest()[:20]
        for i in data.index
    ]
    data.index.name = "key"
    return data.sort_index()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["inputs", "outcomes"])
    args = cli.parse_args()
    if args.mode == "inputs":
        source = keyed(read_source(fetch(DESIGN["source"])), "source")
        source[["earlier", "later"]].to_csv(
            ROOT / "development.csv", float_format="%.8f"
        )
    outcomes = args.mode == "outcomes"
    target = keyed(read_target(fetch(DESIGN["target"]), outcomes), "target")
    target.to_csv(
        ROOT / ("target_outcomes.csv" if outcomes else "target_inputs.csv"),
        float_format="%.8f",
    )


if __name__ == "__main__":
    main()
