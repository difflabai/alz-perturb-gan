"""Collect the frozen studies from the same registry snapshot."""

import argparse
import json
import sys
from pathlib import Path

from screen import SNAPSHOT, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direct_trials"))
from fetch import CONTEXT, EFFECTS, collect, get


def main(cache):
    if (
        json.loads((cache / "version.json").read_text())["dataTimestamp"] != SNAPSHOT
        or get("version")["dataTimestamp"] != SNAPSHOT
    ):
        raise ValueError("changed snapshot")
    collect(
        {v["trial"] for v in load("frozen.csv")},
        cache,
        [("context", CONTEXT), ("results", EFFECTS)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    main(p.parse_args().cache)
