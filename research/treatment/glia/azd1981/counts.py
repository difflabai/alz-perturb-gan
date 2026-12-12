"""Read S8C and S9 with no imputation of overlapping animal markers."""

import argparse
import subprocess
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from transfer import HERE, MOUSE, input_bytes, save

IMAGES = "sciadv.adv1492_sm.pdf"
DIGEST = "340a651fc0b1ad5051d8ed97530edd6bf973d91778c090eacb7b15957156a8d2"
MOUSE_AXIS = {
    "total": [813, 483, 645, 8000, 835, 532, 867, 617, 900, 599],
    "radial": [1025, 483, 645, 4000, 1047, 534, 1079, 617, 1112, 598],
    "amplifying": [1237, 483, 645, 4000, 1259, 529, 1291, 617, 1323, 600],
    "immature": [384, 1550, 1713, 4000, 405, 1567, 438, 1678, 471, 1651],
    "mature": [1004, 1550, 1713, 4000, 1026, 1581, 1058, 1683, 1091, 1647],
}
HUMAN_AXIS = {
    "DCX": [145, 1227, 1571, 0.15, 175, 1312, 222, 1440, 299, 1361, 345, 1331],
    "caspase": [789, 1222, 1566, 0.3, 820, 1521, 866, 1338, 943, 1508, 989, 1497],
}

# Readable centers in original raster coordinates, top to bottom.
# An incomplete tuple records only individually visible points. In crowded
# clusters we use visible extrema and leave unresolved markers out.
CENTERS = {
    "total": [(521, 525, 532, 535, 543), (614, 619), (595, 602)],
    "radial": [(524, 528, 536, 537, 545), (613, 619), (594, 602)],
    "amplifying": [(519, 524, 528, 533, 541), (609, 619), (596, 603)],
    "immature": [
        (1561, 1569, 1575, 1580),
        (1669, 1674, 1679, 1683, 1687),
        (1640, 1646, 1650, 1654, 1658),
    ],
    "mature": [
        (1567, 1571, 1579, 1586, 1597),
        (1675, 1689),
        (1634, 1641, 1645, 1655, 1661),
    ],
    "DCX": [
        (1276, 1314, 1340),
        (1419, 1440, 1452),
        (1344, 1350, 1383),
        (1298, 1308, 1382),
    ],
    "caspase": [
        (1501, 1519, 1538),
        (1254, 1364, 1388),
        (1476, 1519, 1520),
        (1483, 1490, 1509),
    ],
}


def image(folder):
    f = folder / IMAGES
    input_bytes(f, DIGEST)
    with tempfile.TemporaryDirectory() as name:
        prefix = Path(name) / "azd"
        subprocess.run(
            ["pdfimages", "-f", "14", "-l", "16", str(f), str(prefix)], check=True
        )
        aa = []
        for i, shape in enumerate([(1273, 1857), (1365, 1843)]):
            with Image.open(prefix.with_name(f"azd-{i:03d}.ppm")) as im:
                if im.size != shape:
                    raise ValueError(im.size)
                aa.append(np.asarray(im.convert("RGB"), dtype=float))
        return aa


def tick(img, x, y, human):
    loc = round(y)
    dx1, dx2 = (9, 4) if human else (5, 2)
    trace = img[loc - 8 : loc + 9, x - dx1 : x - dx2].max(2).mean(1)
    pixels = np.flatnonzero(trace < 233)
    if not 0 < len(pixels) < 7 or not np.all(np.diff(pixels) == 1):
        raise ValueError("Tick", x, y)
    return loc - 8 + pixels.mean()


def upper(img, x, y, base, human):
    patch = img[y - 8 : y + 8]
    if human:
        p = patch[:, x + np.r_[-9:-4, 5:10]].min(2).mean(1)
        ink = np.flatnonzero(p < 129)
        if len(ink) < 4:
            raise ValueError("missing bar edge")
        # At the upper edge all eight visible dot means agree within a pixel.
        return y - 8 + ink[0]
    color = 255 - img[round(base) - 16, x]
    dist = (255 - patch[:, x + np.r_[-10:-7, 8:11]]) @ color / (color @ color)
    # Find the upper boundary from the sides independent of the error bar.
    run = np.minimum.accumulate(dist[::-1], axis=0)[::-1] > 0.45
    cols = np.argmax(run, axis=0)[run[-1]]
    if len(cols) < 4 or abs(np.median(cols) - 8) > 3:
        raise ValueError("Unresolved top", x, y)
    return float(y - 8 + np.median(cols) - 0.5)


def measurements(folder):
    c8, c9 = image(folder)
    rows = []
    for kind, im, layout in [
        ("mouse", c9, MOUSE_AXIS),
        ("human_cells", c8, HUMAN_AXIS),
    ]:
        human = kind == "human_cells"
        n = 3 if human else 5
        arms = (
            ("control", "challenge", "drug", "both")
            if human
            else ("control", "challenge", "both")
        )
        for key, (a, b, c, v, *points) in layout.items():
            pos = np.linspace(b, c, 4 if human else 3)
            ticks = [tick(im, a, r, human) for r in pos]
            zero = ticks[-1]
            scale = v / (zero - ticks[0])
            if max(abs(ticks - np.linspace(ticks[0], zero, len(ticks)))) > 1:
                raise ValueError("Axis", key)
            for arm, x, y, centers in zip(
                arms, points[::2], points[1::2], CENTERS[key], strict=True
            ):
                top = upper(im, x, y, zero, human)
                n_read = len(centers)
                diff = np.mean(centers) - top if n_read == n else np.nan
                if n_read > n or abs(diff) > 1:
                    raise ValueError("Readout check", key, arm, diff)
                yy = (zero - np.array(centers)) * scale
                rows.append(
                    {
                        "source": kind,
                        "endpoint": key,
                        "arm": arm,
                        "n": n,
                        "n_read": n_read,
                        "column": x,
                        "zero": zero,
                        "maximum": v,
                        "max_pixel": ticks[0],
                        "reading": top,
                        "units_px": scale,
                        "estimate": (zero - top) * scale,
                        "complete_point_gap_px": diff,
                        "visible_low": yy.min(),
                        "visible_high": yy.max(),
                    }
                )
    return pd.DataFrame(rows)


def effect(x, direction=1):
    a, b, d = x[:3]
    gap = (a - b) * direction
    response = (d - b) * direction
    out = {
        "gap": gap,
        "response": response,
        "fraction": response / gap if gap > 0 else np.nan,
    }
    if len(x) == 4:
        other = (x[3] - a) * direction
        out.update(drug_alone=other, interaction=response - other)
    return out


def worst_single(x, n, mx):
    # The weakest drug-control difference over deletion of one participant
    # from any arm. Assume only that every original point is within the axis.
    # Min and max retained means follow from deleting the largest or smallest.
    for j, val in enumerate(x):
        for v in [max(0.0, (n * val - mx) / (n - 1)), min(mx, n * val / (n - 1))]:
            y = x.copy()
            y[j] = v
            yield y


def effects(groups):
    rows = []
    for (kind, key), block in groups.groupby(["source", "endpoint"], sort=False):
        order = ["control", "challenge", "both"]
        if kind == "human_cells":
            order += ["drug"]
        x = block.set_index("arm").loc[order]
        means = x.estimate.to_numpy()

        def stage(m, direction=-1 if key == "caspase" else 1):
            return effect(m, direction)

        primary = stage(means)
        corners = [
            stage(means + x.units_px.values * shift)
            for shift in product([-2, 2], repeat=len(order))
        ]
        omits = [stage(m) for m in worst_single(means, x.n.iloc[0], x.maximum.iloc[0])]
        visible = []
        for j in range(len(order)):
            v = means.copy()
            for y in [x.visible_low.iloc[j], x.visible_high.iloc[j]]:
                v[j] = (means[j] * x.n.iloc[j] - y) / (x.n.iloc[j] - 1)
                visible.append(stage(v)["response"])
        rows.append(
            dict(
                source=kind,
                endpoint=key,
                **primary,
                fraction_lo=min(a["fraction"] for a in corners),
                fraction_hi=max(a["fraction"] for a in corners),
                min_response=min(a["response"] for a in corners),
                drop_visible_min_response=min(visible),
                drop_axis_min_response=min(a["response"] for a in omits),
                drop_axis_min_fraction=min(a["fraction"] for a in omits),
            )
        )
    return pd.DataFrame(rows)


def compare(predictions, result):
    actual = result.set_index("endpoint").loc[MOUSE]
    y = actual.fraction.to_numpy()
    out = []
    for label, x in predictions.set_index("endpoint").loc[MOUSE].items():
        q = x.to_numpy()
        i, j = np.triu_indices(len(q), 1)
        pairs = 0.5 * (1 + np.sign((q[i] - q[j]) * (y[i] - y[j])))
        sensitivity = []
        for corner in product(
            *zip(actual.fraction_lo, actual.fraction_hi, strict=True)
        ):
            sensitivity.append(abs(q - np.array(corner)).mean())
        out.append(
            {
                "model": label,
                "mae": np.mean(abs(q - y)),
                "excess": np.mean(q - y),
                "order": pairs.mean(),
                "n": len(y),
                "pairs": len(pairs),
                "smallest_corner": min(sensitivity),
                "largest_corner": max(sensitivity),
            }
        )
    return pd.DataFrame(out)


def main(args):
    m = measurements(args.folder)
    z = effects(m)
    pred = pd.read_csv(HERE / "forecast.csv")
    q = compare(pred, z)
    for k, t in [("plot", m), ("outcomes", z), ("errors", q)]:
        save(k, t, args.write)
        if k != "plot":
            print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
