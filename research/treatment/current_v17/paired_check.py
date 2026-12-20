"""Require a real optimization and a shuffled-target control before any screen."""

import argparse
import json
from pathlib import Path

import paired_model as model


def gate(rows):
    for k in model.SEEDS:
        v = {r["task"]: r for r in rows if r["seed"] == k and r["steps"] == 400}
        if set(v) != {"known", "shuffle"} or not (
            v["known"]["ratio"] < 0.2 and v["shuffle"]["ratio"] > 0.8
        ):
            raise ValueError("Synthetic control failed")


def main(cache, check):
    records = []
    for seed in model.SEEDS:
        if cache:
            records += json.loads((cache / f"paired-demo-{seed}.json").read_text())
        else:
            records += model.calibration(seed)
    gate(records)
    file = Path(__file__).parent / "paired" / "synthetic.json"
    text = json.dumps(records, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if check:
        if file.read_text() != text:
            raise ValueError("Changed synthetic control")
    else:
        file.parent.mkdir(exist_ok=True)
        file.write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
