"""Check the reported time gain against integration on a denser figure grid."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from read_figure import color_masks, trace
from score import integrate

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    design = json.loads((ROOT / "design.json").read_text())
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != design["image_sha256"]:
        raise ValueError("Source hash mismatch")
    masks = color_masks(args.image)
    dense = np.linspace(0, design["horizon"], 257)
    areas = {}
    for arm, color in design["colors"].items():
        curve = trace(masks[color], dense, design, "early")
        areas[arm] = (
            integrate(dense, curve, design["weekly_steps"])[0] * design["days_per_unit"]
        )
    checked = pd.read_csv(ROOT / "areas.csv")
    recorded_gain = checked.loc[
        (checked.window == "full") & (checked.arm == "active_minus_control"), "days"
    ].item()
    dense_gain = areas["active"] - areas["control"]
    result = {
        "landmarks": len(dense),
        "dense_gain_days": round(dense_gain, 6),
        "primary_gain_days": round(recorded_gain, 6),
        "difference_days": round(dense_gain - recorded_gain, 6),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
