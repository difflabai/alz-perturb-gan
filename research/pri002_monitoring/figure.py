"""Audit the disputed curve against the published image and display both source readings."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

# isort: split
from cohort import COLS, HERE, TIMES, profiles, table

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILE = "41467_2025_59295_Fig1_HTML.jpg"
DIGEST = "a2c04391e523e92df6a2834456c97b5bef4fd636ce4fe55602e546e55bf90495"


def figure(cache, write, plot):
    path = cache / FILE
    data = (
        path.read_bytes()
        if path.exists()
        else urlopen(
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/" + FILE, timeout=45
        ).read()
    )
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Published figure changed")
    if not path.exists():
        path.write_bytes(data)
    pixels = np.asarray(Image.open(BytesIO(data)).convert("RGB"), dtype=int)
    assert pixels.shape == (292, 673, 3)
    # Follow the solid upper gray trace through four visually separated points in the day-28 panel.
    # Axis ticks place zero at y=247 and 40 ng/mL at y=41 in the original JPEG.
    cases = pd.read_csv(HERE / "source_sensitivity.csv").set_index("scenario")
    h = profiles(cache, 28).dropna()
    original = h.loc[4, COLS].to_numpy()
    corrected = original.copy()
    corrected[[1, 3]] = cases.loc[
        "summary_consistent", ["person4_half", "person4_two"]
    ].to_numpy()
    measured = []
    for i, (x, top, bottom) in enumerate(
        [(444, 84, 90), (476, 119, 125), (540, 157, 165), (667, 186, 194)], start=1
    ):
        strip = pixels[top : bottom + 1, x]
        at = (
            np.where(
                (strip.max(axis=1) - strip.min(axis=1) < 18)
                & (strip.mean(axis=1) < 145)
            )[0]
            + top
        )
        assert len(at) > 0
        estimate = (247 - at.mean()) * 40 / (247 - 41)
        measured.append(
            {
                "hour": TIMES[i],
                "pixel_x": x,
                "pixel_y": at.mean(),
                "figure_ng_ml": estimate,
                "workbook_ng_ml": original[i],
                "summary_consistent_ng_ml": corrected[i],
            }
        )
        assert abs(estimate - corrected[i]) < 0.5
    table("published_curve.csv", pd.DataFrame(measured), write)
    if not plot:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.1, 4), layout="constrained")
    ax.plot(TIMES, original, "o--", label="Deposited profile", color="#9c492a")
    ax.plot(
        TIMES,
        corrected,
        "o-",
        label="Consistent with reported peak and area",
        color="#155a82",
    )
    ax.scatter(
        TIMES[1:],
        [m["figure_ng_ml"] for m in measured],
        s=70,
        facecolors="none",
        edgecolors="#222",
        label="Read from published curve",
        zorder=5,
    )
    ax.set(
        xlabel="Hours after dose",
        ylabel="PRI-002 in plasma (ng/mL)",
        title="Two versions of participant 4’s profile",
        xticks=[0, 0.5, 1, 2, 3, 4],
        ylim=(0, 37),
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    known = h.drop(4)
    bx.scatter(known.c1, known.late, color="#155a82")
    for j, r in known.iterrows():
        bx.annotate(
            str(j),
            (r.c1, r.late),
            xytext=({1: (-10, -8), 5: (4, -8), 7: (-5, 7)}.get(j, (4, 3))),
            textcoords="offset points",
            fontsize=8,
        )
    vals = cases.person4_late
    bx.plot([original[2], original[2]], vals, "--", color="#9c492a")
    bx.scatter([original[2]] * 2, vals, marker="s", color="#9c492a")
    bx.annotate(
        "4",
        (original[2], vals.iloc[1]),
        xytext=(4, 3),
        textcoords="offset points",
        fontsize=8,
    )
    bx.set(
        xlabel="One-hour plasma concentration (ng/mL)",
        ylabel="Two- to four-hour exposure (ng·h/mL)",
        title="The three lowest exposures agree",
    )
    for axis in [ax, bx]:
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontsize(11)
    fig.savefig(HERE / "exposure_monitoring.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    figure(a.cache, a.write, a.plot)
