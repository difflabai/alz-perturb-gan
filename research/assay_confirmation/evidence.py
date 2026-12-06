"""Read four-group figure measurements and calculate descriptive treatment contrasts."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent


def run(check_sources):
    figure = json.loads((ROOT / "evidence_source.json").read_text())
    if check_sources:
        with urlopen(figure["url"], timeout=30) as response:
            if hashlib.sha256(response.read()).hexdigest() != figure["sha256"]:
                raise ValueError("Changed figure")
    zero, high = figure["axis_y"]
    factor = figure["high_value"] / (zero - high)
    raw_values = {k: (zero - y) * factor for k, y in figure["bar_top_y"].items()}
    records = []
    for drug in figure["drugs"]:
        reference, challenged, treated, treated_reference = [
            raw_values[k] for k in drug["groups"]
        ]
        records.append(
            {
                "drug": drug["name"],
                "nominal_uM": drug["uM"],
                "endpoint": figure["endpoint"],
                "reference_vehicle": reference,
                "challenged_vehicle": challenged,
                "challenged_treated": treated,
                "reference_treated": treated_reference,
                "gain_with_challenge": treated - challenged,
                "gain_in_reference": treated_reference - reference,
                "difference_in_gains": (treated - challenged)
                - (treated_reference - reference),
            }
        )
    pd.DataFrame(records).to_csv(
        ROOT / "functional_context.csv", index=False, float_format="%.2f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true")
    run(parser.parse_args().check_sources)
