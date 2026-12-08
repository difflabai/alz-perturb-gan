"""Read the FDA subgroup forest plots independently of the printed point estimates."""

import argparse
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sources import HERE, source


def render(path, page):
    raw = subprocess.check_output(
        [
            "pdftoppm",
            "-f",
            str(page),
            "-l",
            str(page),
            "-r",
            "130",
            "-singlefile",
            "-png",
            str(path),
        ]
    )
    return np.asarray(Image.open(BytesIO(raw))).astype(int)


def estimates(cache):
    pdf = source(cache, "leq-fda.pdf")
    source(cache, "leq-review.pdf")
    src = pd.read_csv(HERE / "development.csv").set_index(["endpoint", "copies"])
    # Full slide at 130 dpi; each pair of x coordinates anchors zero and one point.
    panels = [
        ("CDR-SB", 17, 240, 608, 449, 157, [283, 404, 466]),
        ("ADAS-Cog14", 18, 240, 485, 416, 40.4, [271, 387, 446]),
        ("ADCS-MCI-ADL", 18, 885, 1150, 1087, 42.6, [271, 387, 446]),
    ]
    out = []
    for endpoint, page, left, right, zero, unit, ys in panels:
        image = render(pdf, page)
        for copies, y in enumerate(ys):
            box = image[y - 8 : y + 9, left:right]
            r, g, b = box.transpose(2, 0, 1)
            purple = (r > 70) & (r < 210) & (b > 65) & (g < 75) & (abs(r - b) < 45)
            xs = np.flatnonzero(purple.any(axis=0)) + left
            marker = np.flatnonzero(purple.sum(axis=0) >= 8) + left
            # All three slide panels display benefit to the left. The separate review
            # prints original-scale signed estimates, with ADL benefit to the right.
            estimate = (zero - marker.mean()) / unit
            lower, upper = (zero - np.array([xs.max(), xs.min()])) / unit
            row = src.loc[(endpoint, copies)]
            published = row.difference_active_minus_placebo * np.sign(
                row.overall_active_minus_placebo
            )
            assert abs(estimate - published) < 0.035 and lower < published < upper
            out.append(
                (
                    endpoint,
                    copies,
                    row.placebo_n,
                    row.active_n,
                    published,
                    lower,
                    upper,
                    estimate,
                )
            )
    return pd.DataFrame(
        out,
        columns=[
            "endpoint",
            "copies",
            "placebo_n",
            "active_n",
            "benefit",
            "lower",
            "upper",
            "raster_estimate",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    d = estimates(args.cache)
    out = HERE / "lecanemab.csv"
    value = d.to_csv(index=False, float_format="%.8g", lineterminator="\n")
    if args.write:
        out.write_text(value)
    elif out.read_text() != value:
        raise ValueError("Source plot reconstruction differs")
