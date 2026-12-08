"""Independently check raster bars, archive pairs and scores against saved data."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import find_objects, label
from source import HERE, pdf


def runs(line):
    return [obj[0] for obj in find_objects(label(line)[0])]


def raster_bars(path, donor):
    pdf(path)
    with tempfile.TemporaryDirectory() as temp:
        prefix = Path(temp) / "figure"
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                "288",
                "-f",
                "15",
                "-l",
                "15",
                "-singlefile",
                "-png",
                str(path),
                str(prefix),
            ],
            check=True,
        )
        colors = np.asarray(Image.open(prefix.with_suffix(".png")).convert("RGB"))
    ink = colors.min(axis=2) < 210
    start, stop = (1220, 1760) if donor == "Br1" else (430, 965)
    ticks = np.array(
        [(s.start + s.stop - 1) / 2 + start for s in runs(ink[start:stop, 1260])]
    )
    assert len(ticks) == (7 if donor == "Br1" else 8)
    assert np.ptp(np.diff(ticks)) <= 1
    mid = round(ticks[-2])
    columns = runs(ink[mid, 1280:1958])
    top = []
    for s in columns:
        x = 1280 + (s.start + s.stop - 1) // 2
        (edge,) = [r for r in runs(ink[:, x]) if r.start <= mid < r.stop]
        top.append(edge.start)
    # The left and right outlines of a bar meet its horizontal top.
    both = np.array(top).reshape(-1, 2)
    assert np.max(np.abs(np.diff(both, axis=1))) <= 4
    units = (
        (ticks[-1] - both.mean(axis=1))
        * (50 * (len(ticks) - 1))
        / (ticks[-1] - ticks[0])
    )
    reference = pd.read_csv(HERE / f"{donor}_bars.csv").bar.to_numpy()
    assert units.shape == reference.shape
    discrepancy = np.max(np.abs(units - reference))
    assert discrepancy < 3, discrepancy
    print(
        f"{donor}: {len(units)} bar heights independently recovered, max difference {discrepancy:.2f} normalized points"
    )


def verify_scores():
    raw = pd.read_csv(HERE / "Br1_markers.csv", dtype={"arm": str})
    test = pd.read_csv(HERE / "Br4_markers.csv", dtype={"arm": str})
    bars = pd.read_csv(HERE / "Br4_bars.csv", dtype={"arm": str}).set_index(
        ["antibody", "arm"]
    )
    records = []
    pairs = list((HERE / "weights").glob("*-primary-*.npz"))
    assert len(pairs) == 30
    same = 0
    for path in pairs:
        with (
            np.load(path) as one,
            np.load(
                path.with_name(path.name.replace("-primary-", "-challenger-"))
            ) as two,
        ):
            assert set(one.files) == set(two.files)
            same += int(all(np.array_equal(one[key], two[key]) for key in one.files))
    for (ab, arm), frame in test.groupby(["antibody", "arm"]):
        if arm not in {"3", "5"} or ab == "bevacizumab":
            continue
        y = np.sort(frame.fepsp.to_numpy())
        empirical = raw[(raw.antibody == ab) & (raw.arm == arm)].fepsp.to_numpy()
        pooled = []
        for seed in (22, 251):
            with np.load(HERE / "weights" / f"{ab}-{arm}-primary-{seed}.npz") as fit:
                pooled.append(fit["draws_3000"].astype(float) * fit["sd"] + fit["mean"])
        for method, x in [
            ("primary", np.concatenate(pooled)),
            ("empirical", empirical),
        ]:
            x = np.sort(x)
            grid = np.unique(np.concatenate([x, y]))
            f = np.searchsorted(x, grid[:-1], side="right") / len(x)
            g = np.searchsorted(y, grid[:-1], side="right") / len(y)
            crps = np.dot(np.diff(grid), f**2 * (1 - g) + (1 - f) ** 2 * g)
            records.append(
                (
                    method,
                    abs(x.mean() - y.mean()),
                    abs(x.mean() - bars.loc[(ab, arm), "bar"]),
                    crps,
                )
            )
    metrics = ["marker_error", "bar_error", "crps"]
    independent = (
        pd.DataFrame(records, columns=["method", *metrics]).groupby("method").mean()
    )
    published = pd.read_csv(HERE / "model_scores.csv")
    for method, seed, step in [
        ("primary", "ensemble", 3000),
        ("empirical", "source", 0),
    ]:
        row = published[
            (published.method == method)
            & (published.seed == seed)
            & (published.updates == step)
        ]
        np.testing.assert_allclose(
            row[metrics].iloc[0].to_numpy(), independent.loc[method], rtol=1e-8
        )
    print(
        f"{same}/{len(pairs)} paired settings identical across saved arrays; all six active-arm score comparisons verified"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--donor", choices=["Br1", "Br4", "both"], default="both")
    args = parser.parse_args()
    for donor in ["Br1", "Br4"] if args.donor == "both" else [args.donor]:
        raster_bars(args.pdf, donor)
    if args.donor == "both":
        verify_scores()
