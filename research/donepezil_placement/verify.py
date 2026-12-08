"""Check visible chart landmarks in a second rendering and recompute final forecasts."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import find_objects, label

from source import HERE, SHA, table


def centers(mask, offset):
    return [
        (s[0].start + s[0].stop - 1) / 2 + offset for s in find_objects(label(mask)[0])
    ]


def raster(pdf, write):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == SHA
    with tempfile.TemporaryDirectory() as tmp:
        name = Path(tmp) / "page"
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                "6",
                "-l",
                "6",
                "-r",
                "300",
                "-singlefile",
                "-png",
                str(pdf),
                str(name),
            ],
            check=True,
        )
        a = np.asarray(Image.open(name.with_suffix(".png")).convert("RGB"))
    dark = a.max(axis=2) < 70
    xt = centers(dark[1181, 420:1360], 420)
    yt = centers(dark[648:1185, 435], 648)
    assert len(xt) == 9 and len(yt) == 11
    rows = []
    monthly = pd.concat(
        [pd.read_csv(HERE / f"{s}.csv") for s in ["source", "reserved"]]
    ).set_index(["arm", "month"])
    for arm, c in zip(
        "ABCD",
        [(29, 80, 160), (178, 13, 53), (98, 185, 44), (145, 95, 182)],
        strict=True,
    ):
        color = (a[650:1175, 438:1355] == c).all(axis=2)
        for month in [6, 12, 24, 36]:
            x = round(np.interp(month, np.arange(0, 49, 6), xt)) - 438
            # Restrict to uniquely visible horizontal plateaus across the selected pixel columns.
            yy = centers(color[:, x : x + 3].sum(axis=1) >= 2, 650)
            val = (yt[-1] - yy[0]) / (yt[-1] - yt[0]) if len(yy) == 1 else np.nan
            expected = monthly.loc[(arm, month), "risk"]
            rows.append((arm, month, val, expected, 100 * (val - expected)))
    out = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "month",
            "raster_risk",
            "vector_risk",
            "raster_minus_vector_points",
        ],
    )
    assert (
        out.raster_risk.count() >= 12
        and out.raster_minus_vector_points.abs().max() < 1.6
    )
    table(out, "raster_check.csv", write)


def decisions():
    predictions = pd.read_csv(HERE / "predictions.csv")
    results = pd.read_csv(HERE / "scores.csv")
    measured = (
        pd.read_csv(HERE / "reserved.csv")
        .pivot(index="month", columns="arm", values="risk")[["B", "D"]]
        .iloc[1:13]
        .to_numpy()
    )
    for method in ["primary", "challenger"]:
        series = []
        for arm, action in [("A", "stop"), ("C", "continue")]:
            rates = []
            for seed in [22, 251]:
                with np.load(HERE / "weights" / f"{arm}-{method}-{seed}.npz") as f:
                    pairs = f["draws_3000"].astype(float) * f["sd"] + f["mean"]
                vals = []
                for month in range(1, 13):
                    dist = abs(pairs[:, 0] - month)
                    cut = np.partition(dist, 1023)[1023]
                    # Resolve ties by original draw index, matching the frozen rule.
                    idx = np.r_[
                        np.flatnonzero(dist < cut),
                        np.flatnonzero(dist == cut)[: 1024 - (dist < cut).sum()],
                    ]
                    vals.append(np.clip(pairs[idx, 1], 0, None).mean())
                rates.append(np.r_[vals, [np.clip(pairs[:, 1], 0, None).mean()] * 36])
            survival = np.cumprod(np.exp(-np.mean(rates, axis=0)))
            block = predictions.query(
                "method==@method and seed=='ensemble' and updates==3000 and future=='arm' and action==@action"
            ).sort_values("month")
            np.testing.assert_allclose(1 - survival, block.risk.iloc[1:], atol=1e-9)
            series.append(1 - survival[:12])
        error = 100 * np.mean(
            abs((series[0] - series[1]) - (measured[:, 0] - measured[:, 1]))
        )
        primary = results.query(
            "method==@method and seed=='ensemble' and updates==3000 and future=='arm' and stratum=='memantine' and anchor=='baseline' and period=='year1'"
        )
        np.testing.assert_allclose(error, primary.gap_mae_points.item(), atol=1e-8)
    print("Verified independent final probabilities and held-out gap scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    raster(a.pdf, a.write)
    decisions()
