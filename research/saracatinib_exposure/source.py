"""Recover each participant's paired concentrations from the vector markers in Figure 1."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
from lxml import etree

HERE = Path(__file__).resolve().parent
HASH = "d0ab3b7b554e184ab0c90d601ab68082de7ab7e39e4bf38369ba28186c1adf65"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4396171.1/PMC4396171.1.pdf"
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
COLORS = {
    "rgb(100%, 14.901733%, 0%)": 125,
    "rgb(1.567078%, 19.999695%, 100%)": 100,
    "rgb(0%, 0%, 0%)": 50,
}


def save(data, name, write):
    path = HERE / name
    payload = data.to_csv(
        index=False, float_format="%.10g", lineterminator="\n"
    ).encode()
    if write:
        path.write_bytes(payload)
    elif payload != path.read_bytes():
        raise ValueError(f"Changed table: {name}")


def document(cache):
    path = cache / "dose.pdf"
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise ValueError("Different phase Ib PDF")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def numbers(s):
    return np.array([float(v) for v in re.findall(NUMBER, s)])


def axes(root, origin):
    scales = {}
    for p in root.xpath('//*[local-name()="path" and @stroke and @transform]'):
        matrix = numbers(p.get("transform"))
        xy = numbers(p.get("d"))
        if len(matrix) != 6 or len(xy) != 4:
            continue
        a, b, c, d, e, f = matrix
        if not (abs(e - origin) < 1 and 224 < f < 226):
            continue
        z = xy.reshape(-1, 2) @ np.array([[a, b], [c, d]]) + [e, f]
        dx, dy = z[1] - z[0]
        if dx > 95 and abs(dy) < 0.05:
            scales["x"] = (z[0, 0], dx)
        if -dy > 95 and abs(dx) < 0.05:
            scales["y"] = (z[0, 1], -dy)
    assert len(scales) == 2
    return scales


def points(cache):
    with TemporaryDirectory() as tmp:
        svg = Path(tmp) / "page.svg"
        subprocess.run(
            [
                "pdftocairo",
                "-f",
                "7",
                "-l",
                "7",
                "-svg",
                str(document(cache)),
                str(svg),
            ],
            check=True,
        )
        root = etree.parse(str(svg))
    ax, bx = axes(root, 180), axes(root, 325)
    independent = {50: [], 100: [], 125: []}
    rows = []
    for p in root.xpath('//*[local-name()="path" and @fill]'):
        dose = COLORS.get(p.get("fill"))
        if dose is None or p.get("transform"):
            continue
        path = p.get("d")
        xy = numbers(path).reshape(-1, 2)
        if len(xy) < 3:
            continue
        width, height = np.ptp(xy, axis=0)
        if not (5.5 < width < 6.4 and 5.5 < height < 6.4):
            continue
        x, y = (xy.max(axis=0) + xy.min(axis=0)) / 2
        if 188 < x < 255 and 115 < y < 225:
            independent[dose].append((ax["y"][0] - y) / ax["y"][1] * 15)
        elif 327 < x < 435 and 145 < y < 224:
            rows.append(
                {
                    "dose_mg": dose,
                    "x_pdf": x,
                    "y_pdf": y,
                    "free_plasma_nM": (x - bx["x"][0]) / bx["x"][1] * 50,
                    "csf_nM": (bx["y"][0] - y) / bx["y"][1] * 20,
                }
            )
    frame = (
        pd.DataFrame(rows)
        .sort_values(["dose_mg", "free_plasma_nM"])
        .reset_index(drop=True)
    )
    frame.insert(0, "point", np.arange(1, len(frame) + 1))
    assert frame.groupby("dose_mg").size().to_dict() == {50: 6, 100: 6, 125: 5}
    for dose, idx in frame.groupby("dose_mg").groups.items():
        ordered = frame.loc[idx].sort_values("csf_nM").index
        frame.loc[ordered, "panel_A_csf_nM"] = np.sort(independent[dose])
    np.testing.assert_allclose(frame.csf_nM, frame.panel_A_csf_nM, atol=0.13)
    assert 0.959 < frame.free_plasma_nM.corr(frame.csf_nM) ** 2 < 0.981
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save(points(a.cache), "participants.csv", a.write)
