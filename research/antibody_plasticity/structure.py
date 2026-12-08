"""Read the horizontal summary lines for normalized neurite length in Figure 4."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import find_objects, label
from source import pdf, table


def extract(path, write):
    pdf(path)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "pdfimages",
                "-f",
                "12",
                "-l",
                "12",
                "-png",
                str(path),
                str(Path(tmp) / "plot"),
            ],
            check=True,
        )
        black = (
            np.asarray(Image.open(Path(tmp) / "plot-000.png").convert("RGB")).max(
                axis=2
            )
            < 100
        )
    assert black.shape == (2018, 1595)
    names = [
        "vehicle",
        "challenge",
        "aducanumab",
        "BAN2401",
        "bapineuzumab",
        "gantenerumab",
        "SAR228810",
        "1C22",
        "bevacizumab",
    ]
    rows = []
    for donor, y0, y1 in [("Br2", 120, 540), ("Br3", 800, 1220), ("Br1", 1468, 1890)]:
        ticks = [
            (s[0].start + s[0].stop - 1) / 2 + y0
            for s in find_objects(label(black[y0:y1, 1000])[0])
        ]
        assert len(ticks) == 6 and np.allclose(np.diff(ticks), 82, atol=1)
        for name, x in zip(
            names, [1042, 1107, 1170, 1234, 1298, 1362, 1426, 1490, 1553]
        ):
            start, stop = int(ticks[0] + 4), int(ticks[-1] - 4)
            widths = []
            for y in range(start, stop):
                segments = find_objects(label(black[y, x - 29 : x + 30])[0])
                widths.append(max([s[0].stop - s[0].start for s in segments] or [0]))
            width = max(widths)
            ys = np.flatnonzero(np.asarray(widths) >= width - 1) + start
            assert 40 <= width <= 46 and np.ptp(ys) <= 5
            center = ys.mean()
            normalized = (ticks[-1] - center) * 1.25 / (ticks[-1] - ticks[0])
            rows.append((donor, name, center, normalized))
    out = pd.DataFrame(
        rows, columns=["donor", "antibody", "mean_line_y", "normalized_neurite_length"]
    )
    controls = out.pivot(
        index="donor", columns="antibody", values="normalized_neurite_length"
    )
    out["fraction_restored"] = (
        out.normalized_neurite_length - out.donor.map(controls.challenge)
    ) / out.donor.map(controls.vehicle - controls.challenge)
    out["active_rank"] = (
        out[~out.antibody.isin(["vehicle", "challenge", "bevacizumab"])]
        .groupby("donor")
        .fraction_restored.rank(ascending=False, method="min")
    )
    table(out, "neurites.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    extract(a.pdf, a.write)
