"""Repeat the neuron prompts with only the generation limit changed."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from generate import batches, run, snapshot

EXTENDED = HERE / "extended"


def longer(folder, sd):
    assert folder == EXTENDED
    yield from batches(HERE, sd, cap=8192)


def check():
    rows = []
    for name, cfg, _, _ in longer(EXTENDED, snapshot()):
        base = json.loads((HERE / "draws" / name).read_text())
        large = json.loads((EXTENDED / "draws" / name).read_text())
        assert base["config"] == {**cfg, "cap": 320} and large["config"] == cfg
        for key, a, b in zip(cfg["keys"], base["rows"], large["rows"], strict=True):
            rows.append(
                {
                    "profile": cfg["profile"],
                    "seed": cfg["seed"],
                    "exposure": key,
                    "same_prefix": b["text"].startswith(a["text"].rstrip("�")),
                    "capped": b["truncated"],
                    "tokens": b["tokens"],
                }
            )
    assert len(rows) == 153
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        EXTENDED.mkdir(exist_ok=True)
        run([EXTENDED], args.device, longer)
    frame = check()
    path = HERE / "prefix.csv"
    if args.check:
        pd.testing.assert_frame_equal(frame, pd.read_csv(path))
    else:
        frame.to_csv(path, index=False)
    print(frame[["same_prefix", "capped"]].sum())
