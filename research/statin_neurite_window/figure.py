"""Show the held-out reporter responses and distinguish nominal from free concentrations."""

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parent


def plot():
    with (ROOT / "s2_statins.csv").open() as stream:
        drugs = list(csv.DictReader(stream))
    forecasts = json.loads((ROOT / "forecasts.json").read_text())["predictions"]
    pk = json.loads((ROOT / "exposure.json").read_text())
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11.8, 4.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.2, 1]},
    )
    for ax, title in [
        (left, "STMN2 reporter in seven held-out statins"),
        (right, "Pitavastatin exposure"),
    ]:
        ax.set_title(title, loc="left", fontsize=13, pad=16)
        ax.set_xscale("log")
        ax.grid(axis="x", color="0.9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    for i, row in enumerate(drugs):
        name = row["name"]
        observed = float(row["ec50_uM"])
        prediction = 10 ** forecasts[name]["methods"]["primary"]["mean_log10"]
        left.plot([observed, prediction], [i, i], color="#bbbfc2", zorder=1)
        left.scatter(
            observed, i, color="#086663", zorder=2, label="Measured" if i == 0 else None
        )
        left.scatter(
            prediction,
            i,
            facecolors="white",
            edgecolors="#a64720",
            marker="D",
            zorder=2,
            label="ParticleGAN" if i == 0 else None,
        )
    left.set_yticks(
        range(len(drugs)),
        [
            d["name"].replace(" Calcium", " calcium").replace(" Na", " sodium")
            for d in drugs
        ],
    )
    left.invert_yaxis()
    left.set_xlim(0.055, 40)
    left.xaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    left.set_xlabel("Nominal reporter EC50 (µM)")
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False)
    right.set_xlim(0.7, 820)
    right.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    right.set_xlabel("Concentration (nM)")
    right.set_ylim(-0.6, 3.6)
    right.set_yticks(
        [3, 2, 1, 0],
        [
            "Total plasma peak",
            "Estimated free\nplasma peak",
            "Reporter EC50",
            "Per-cell EC50",
        ],
    )
    for y, field, mult in [
        (3, "total_peak_uM", 1000),
        (2, "estimated_unbound_peak_nM", 1),
    ]:
        values = [
            pk[name][field] * mult for name in ("FDA_single_4mg", "study_single_4mg")
        ]
        right.plot(values, [y, y], "o-", color="#525c7d")
    with (ROOT / "s3_per_cell.csv").open() as stream:
        per_cell = next(
            r for r in csv.DictReader(stream) if r["name"] == "Pitavastatin Calcium"
        )
    raw = next(d for d in drugs if d["name"] == "Pitavastatin Calcium")
    right.scatter(float(raw["ec50_uM"]) * 1000, 1, color="#086663")
    right.scatter(
        float(per_cell["per_cell_ec50"]) * 1000,
        0,
        marker="o",
        facecolors="white",
        edgecolors="#086663",
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=155)
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    path = ROOT / "potency.png"
    data = plot()
    if p.parse_args().write:
        path.write_bytes(data)
    else:
        assert data == path.read_bytes()
