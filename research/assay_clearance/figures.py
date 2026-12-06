"""Convert recorded figure coordinates into approximate assay-scale values."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def run(check_sources=False):
    source = json.loads((ROOT / "figure_coordinates.json").read_text())
    if check_sources:
        for asset in source["assets"]:
            with urlopen(asset["url"], timeout=30) as response:
                if hashlib.sha256(response.read()).hexdigest() != asset["sha256"]:
                    raise ValueError(f"Source changed at {asset['url']}")
    records = []
    for panel in source["panels"]:
        # Coordinates in the unscaled source image, measured from its top edge.
        bottom, top = panel["axis_y"]
        if bottom <= top:
            raise ValueError("Expected an upward vertical axis")
        unit = panel["top_value"] / (bottom - top)
        control_y = panel["arms"][0]["y"]
        for arm in panel["arms"]:
            records.append(
                {
                    "panel": panel["panel"],
                    "endpoint": panel["endpoint"],
                    "summary": panel["summary"],
                    "context": panel["context"],
                    "arm": arm["name"],
                    "nominal_uM": arm["dose"],
                    "plotted_n": arm.get("n", ""),
                    "value_approx": round((bottom - arm["y"]) * unit, 2),
                    "difference_from_first_arm_pp_approx": round(
                        (control_y - arm["y"]) * unit, 2
                    ),
                    "one_pixel_pp": round(unit, 3),
                }
            )
    with (ROOT / "functional_measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=records[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true")
    run(parser.parse_args().check_sources)
