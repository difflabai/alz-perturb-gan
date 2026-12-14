"""Generate the aggregate figure only."""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from io import BytesIO
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

path = Path(__file__).resolve().parent


def figure():
    t = pd.read_csv(path / "outcomes.csv").iloc[0]
    r = pd.read_csv(path / "joint.csv").query("train_blocks==19").set_index("rule")
    ink = "#132E3B"
    teal = "#026D68"
    grey = "#455D6C"
    navy = "#285776"
    bg = "#fafbf8"
    fig = plt.figure(figsize=(12, 6.8), facecolor=bg)

    def label(x, y, s, size=12, c=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    label(
        0.045,
        0.932,
        "ALZHEIMER’S     /     RIVASTIGMINE PATCH     /     24 WEEKS",
        11,
        teal,
        True,
    )
    label(
        0.045,
        0.851,
        "81 of 198 people held one score and lost ground on the other",
        21,
        ink,
        True,
    )
    label(
        0.045,
        0.779,
        f"{t.released} people in the released analysis. Scores may include earlier observations. Everyone received the patch.",
        13,
        grey,
    )
    label(0.045, 0.667, "How many held each score?", 15, ink, True)
    label(0.552, 0.667, "Could we predict who held both?", 15, ink, True)
    for x, title in zip(
        (0.227, 0.395), ["Function held", "Function fell"], strict=True
    ):
        label(x, 0.587, title, 11, grey, True, "center")
    for i, (title, y) in enumerate(
        zip(["Cognition\\nheld", "Cognition\\nfell"], (0.47, 0.31), strict=True)
    ):
        label(0.045, y, title.replace("\\n", "\n"), 11, grey, True)
        for j, x in enumerate([0.227, 0.395]):
            value = [t.both, t.only_cog, t.only_adl, t.neither][2 * i + j]
            fill = [teal, "#f9dfb2", "#f9dfb2", "#e2e9ed"][2 * i + j]
            fig.add_artist(
                FancyBboxPatch(
                    (x - 0.078, y - 0.069),
                    0.156,
                    0.138,
                    boxstyle="round,pad=0.001,rounding_size=.012",
                    fc=fill,
                    ec="none",
                    transform=fig.transFigure,
                )
            )
            label(x, y, str(value), 24, "white" if i + j == 0 else ink, True, "center")
    label(0.552, 0.587, "Within-block AUROC with 95% intervals", 11, grey)
    ax = fig.add_axes([0.709, 0.303, 0.218, 0.223], facecolor=bg)
    ax.set(
        xlim=(0.40, 0.75), ylim=(-0.55, 2.55), xticks=[0.4, 0.5, 0.6, 0.7], yticks=[]
    )
    ax.axvline(0.5, color="#7B919D", ls="--")
    ax.axvline(0.65, color="#99431A", ls=":")
    for i, (name, k) in enumerate(
        [
            ("Two scores", "two_scores"),
            ("All 18 measures", "all"),
            ("Random forest", "forest"),
        ]
    ):
        a = r.loc[k]
        y = 2 - i
        ax.plot(
            [a.within_low, a.within_high],
            [y, y],
            lw=2.6,
            color=navy,
            solid_capstyle="round",
        )
        ax.scatter(a.within_auc, y, s=85, color=navy, edgecolor="white", zorder=5)
        label(0.552, 0.303 + 0.223 * (y + 0.55) / 3.1, name, 11, ink)
        label(
            0.957,
            0.303 + 0.223 * (y + 0.55) / 3.1,
            f"{a.within_auc:.3f}",
            11,
            ink,
            True,
            "right",
        )
    ax.spines[:].set_visible(False)
    ax.tick_params(labelsize=10, colors=grey, length=0, pad=2)
    label(0.552, 0.216, "Chance 0.50     ·     Prespecified minimum 0.65", 11, grey)
    label(
        0.045,
        0.164,
        "Held includes exact ties on ADAS-Cog or ADCS-ADL. Blocks are an unverified proxy for study center.",
        11,
        grey,
    )
    label(
        0.045,
        0.11,
        f"{t.unavailable} of {t.enrolled} enrollees are absent. There is no comparison group to estimate benefit from the patch.",
        12,
        ink,
        True,
    )
    label(
        0.045,
        0.051,
        "DiffLab   /   Reanalysis of PLOS ONE, doi.org/10.1371/journal.pone.0182123.s001   /   10,000 block resamples of held predictions",
        9,
        grey,
    )
    buf = BytesIO()
    fig.savefig(buf, dpi=170, format="png")
    plt.close(fig)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = path / "joint.png"
    data = figure()
    if args.write:
        output.write_bytes(data)
    else:
        np.testing.assert_array_equal(
            np.asarray(Image.open(output)), np.asarray(Image.open(BytesIO(data)))
        )


if __name__ == "__main__":
    main()
