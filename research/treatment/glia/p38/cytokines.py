"""Check held-out cytokine errors from public seven-person plots. No person identifiers."""

import argparse
import hashlib
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import ndimage
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from lock import HERE, save

PAPER = "c15deb48f2d427a8fab8071ced405cc9e4bbeb5e263ce96d7c0391aa16205915"
IDS = {"neflamapimod": "CHEMBL119385", "losmapimod": "CHEMBL1088752"}
# Axis tick centers in the published 4140 x 1740 bitmap. Horizontal units are ng/mL.
X = np.array(
    [
        [395.5, 641.5, 885.5, 1129.5, 1375.5, 1619.5],
        [2592.5, 2836.5, 3080.5, 3324.5, 3569.5, 3814.5],
    ]
)
Y = np.array(
    [[193.5, 496.5, 796.5, 1096.5, 1397.5], [195.5, 504.5, 813.5, 1121.5, 1430.5]]
)
POTENCY = {"IL-6": 6.3, "IL-8": 7.1}
METHODS = ["mean", "linear", "blood", "monotone"]


def mass(name):
    table = pd.read_csv(HERE.parent / "registry.csv").set_index("code")
    return Descriptors.MolWt(Chem.MolFromSmiles(table.loc[IDS[name], "parent"]))


def centers(folder):
    src = folder / "PMC13664606.1.pdf"
    if hashlib.sha256(src.read_bytes()).hexdigest() != PAPER:
        raise ValueError("Unexpected source")
    with tempfile.TemporaryDirectory() as d:
        prefix = Path(d) / "page"
        subprocess.run(
            ["pdfimages", "-f", "7", "-l", "7", "-png", str(src), str(prefix)],
            check=True,
        )
        with Image.open(str(prefix) + "-000.png") as im:
            pixels = np.asarray(im.convert("L"))
    assert pixels.shape == (1740, 4140)
    # The markers each contain a black disk with a radius of about 22 pixels.
    dt = ndimage.distance_transform_edt(pixels < 123)
    lab, n = ndimage.label(dt > 14)
    assert n == 14
    points = np.array(
        sorted((x, y) for y, x in ndimage.center_of_mass(dt, lab, np.arange(1, n + 1)))
    )
    assert (points[:7, 0] < 2070).all() and (points[7:, 0] > 2070).all()
    return points.reshape(2, 7, 2)


def axes(panel, xy):
    yscale = np.arange(3, -2, -1) * (200 if panel == 0 else 100)
    return (
        np.polyval(np.polyfit(X[panel], np.arange(6) * 2, 1), xy[..., 0]),
        np.polyval(np.polyfit(Y[panel], yscale, 1), xy[..., 1]),
    )


def reduced_rank(x, y):
    a = rankdata(x)
    b = rankdata(y)
    a -= a.mean()
    b -= b.mean()
    w = (
        np.array(list(itertools.permutations(b)))
        @ a
        / (np.linalg.norm(a) * np.linalg.norm(b))
    )
    assert len(w) == 5040
    return w[0], np.mean(w <= w[0] + 1e-10)


def row_predict(a, b, test, k):
    assert len(a) == len(b) and np.diff(a).min() > 0
    out = [np.mean(b)]
    for x, t in [(a, test), (a / (a + k), test / (test + k))]:
        z = x - x.mean()
        out.append(b.mean() + (t - x.mean()) * ((b - b.mean()) @ z) / (z @ z))
    iso = isotonic_regression(b, increasing=False).x
    out.append(np.interp(test, a, iso))
    return out


def predictions(x, y, k):
    return np.array(
        [row_predict(np.delete(x, i), np.delete(y, i), a, k) for i, a in enumerate(x)]
    )


def evaluation(x, y, k):
    p = predictions(x, y, k)
    mse = ((p - y[:, None]) ** 2).mean(0)
    return p, np.sqrt(mse), 1 - mse / mse[0]


def analysis(points, draws=1000):
    rng = np.random.default_rng(20261212)
    metrics, stress, extractions, ranks = [], [], [], []
    for j, (outcome, potency) in enumerate(POTENCY.items()):
        k = potency * mass("neflamapimod") / 1000
        xy = points[j]
        x, y = axes(j, xy)
        assert len(x) == 7 and np.diff(x).min() > 0.04
        p, rmse, gain = evaluation(x, y, k)
        rho, prob = reduced_rank(x, y)
        ranks.append({"outcome": outcome, "rho": rho, "negative_rank_p": prob})
        for i in range(7):
            extractions.append(
                {
                    "outcome": outcome,
                    "order": i + 1,
                    "pixel_x": xy[i, 0],
                    "pixel_y": xy[i, 1],
                    "trough_ng_ml": x[i],
                    "change_pct": y[i],
                    **dict(zip(METHODS, p[i], strict=True)),
                }
            )
        omit = np.stack(
            [evaluation(np.delete(x, i), np.delete(y, i), k)[-1] for i in range(7)]
        )
        for i, values in enumerate(omit):
            stress.append(
                {
                    "outcome": outcome,
                    "omit_order": i + 1,
                    **dict(zip(METHODS, values, strict=True)),
                }
            )
        xx, yy = axes(j, xy + rng.uniform(-2, 2, (draws, 7, 2)))
        runs = np.stack([evaluation(a, b, k)[-1] for a, b in zip(xx, yy, strict=True)])
        for i, method in enumerate(METHODS):
            metrics.append(
                {
                    "outcome": outcome,
                    "method": method,
                    "k_ng_ml": k if method == "blood" else np.nan,
                    "rmse_pp": rmse[i],
                    "gain": gain[i],
                    "min_omit": omit[:, i].min(),
                    "max_omit": omit[:, i].max(),
                    "positive_omit": (omit[:, i] > 0).sum(),
                    "positive_jitter": (runs[:, i] > 0).mean(),
                    "p025": np.quantile(runs[:, i], 0.025),
                    "p975": np.quantile(runs[:, i], 0.975),
                }
            )
    results = pd.DataFrame(metrics)
    ranks = pd.DataFrame(ranks).sort_values("negative_rank_p")
    ranks["holm"] = (ranks.negative_rank_p * [2, 1]).cummax().clip(upper=1)
    check = results[results.method.eq("blood")]
    ok = check.gain.ge(0.10) & check.min_omit.gt(0) & check.positive_jitter.ge(0.95)
    decision = pd.DataFrame(
        [
            {
                "outcomes": len(ok),
                "passed": int(ok.sum()),
                "replication_priority": ok.all(),
            }
        ]
    )
    return {
        "cytokine_plot": pd.DataFrame(extractions),
        "cytokine_omit": pd.DataFrame(stress),
        "cytokine_performance": results,
        "cytokine_rank": ranks,
        "cytokine_check": decision,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    tables = analysis(centers(args.folder))
    for file, df in tables.items():
        save(file + ".csv", df, args.write)
    print(tables["cytokine_performance"].round(3).to_string(index=False))
    print(tables["cytokine_rank"].round(4).to_string(index=False))
    print(tables["cytokine_check"].to_string(index=False))
