"""Download only public trial summaries for the locked set on its original release."""

import argparse
import json
import sys
from pathlib import Path

from scan import ROOT, read

sys.path.insert(0, str(ROOT.parent / "direct_trials"))
from fetch import CONTEXT, EFFECTS, collect, get

STAMP = "2026-12-16T10:00:05"


def main(root):
    version = json.loads((root / "version.json").read_text())
    if version["dataTimestamp"] != STAMP or get("version") != version:
        raise ValueError("Release changed. Keep the archived evidence.")
    ids = {r["trial"] for r in read("frozen.csv")}
    collect(ids, root / "aggregate", [("results", EFFECTS), ("context", CONTEXT)])
    if get("version") != version:
        raise ValueError("Changed registry release")
    print(len(ids), "trials on", STAMP)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
