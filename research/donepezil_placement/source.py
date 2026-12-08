"""Read monotone vector steps in DOMINO Figure 2A (PDF page 6)."""

import argparse
import hashlib
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://www.centre-alzheimer-jeunes.fr/wp-content/uploads/2018/07/Howard-LancetNeurol2015.pdf"
SHA = "8936b47ce9cb35247a380da5c78412b0e485d632745ee4dfa40ebd73506c99ed"
NUM = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
COLORS = {"A": 11, "B": 70, "C": 38, "D": 57}


def table(frame, name, write):
    data = frame.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(data)
    elif path.read_text() != data:
        raise ValueError(f"Replay differs for {name}")


def paths(pdf):
    if not pdf.exists():
        with urlopen(URL, timeout=30) as response:
            payload = response.read()
        assert hashlib.sha256(payload).hexdigest() == SHA
        pdf.write_bytes(payload)
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == SHA
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "page.svg"
        subprocess.run(
            ["pdftocairo", "-f", "6", "-l", "6", "-svg", str(pdf), str(path)],
            check=True,
        )
        doc = ET.parse(path)
    for p in doc.findall(".//{*}path"):
        if (
            p.get("stroke")
            and p.get("transform")
            and set(re.findall(r"[MLCZ]", p.get("d"))) <= {"M", "L"}
        ):
            t = list(map(float, re.findall(NUM, p.get("transform"))))
            coords = np.array(list(map(float, re.findall(NUM, p.get("d"))))).reshape(
                -1, 2
            )
            v = coords @ np.array([[t[0], t[1]], [t[2], t[3]]]) + t[4:]
            rgb = tuple(round(float(x)) for x in re.findall(NUM, p.get("stroke")))
            yield rgb, v


def read(pdf, split, write):
    elements = list(paths(pdf))
    # Actual origin, 48-month tick and full height of the probability axis.
    xticks = sorted(
        v[0, 0]
        for _, v in elements
        if len(v) == 2
        and abs(v[0, 0] - v[1, 0]) < 0.01
        and 281.4 < v[0, 1] < 281.45
        and 284 < v[1, 1] < 284.3
    )
    assert len(xticks) == 9 and np.ptp(np.diff(xticks)) < 0.03
    (axis,) = [
        v
        for _, v in elements
        if len(v) == 2
        and 105.9 < v[0, 0] < 106
        and 281.3 < v[0, 1] < 281.4
        and 158 < v[1, 1] < 159
    ]
    y0, y1 = axis[:, 1]
    rows = []
    steps = []
    for arm, color in COLORS.items():
        if split == "source" and arm not in ("A", "C"):
            continue
        (line,) = [
            v
            for rgb, v in elements
            if rgb[0] == color
            and len(v) > 60
            and 150 < v[:, 1].min() < 280
            and v[:, 1].max() < 283
        ]
        month = (line[:, 0] - xticks[0]) * 48 / (xticks[-1] - xticks[0])
        risk = (y0 - line[:, 1]) / (y0 - y1)
        assert np.all(np.diff(month) >= -1e-6) and np.all(np.diff(risk) >= -1e-6)
        assert month[-1] >= 47.95
        dates = np.r_[0, month[np.r_[False, np.diff(risk) > 0]]]
        risks = np.r_[0, risk[np.r_[False, np.diff(risk) > 0]]]
        for t, value in zip(dates, risks):
            if (arm in ("A", "C") and t <= 12) == (split == "source"):
                steps.append((arm, t, value))
        for m in range(49):
            if (arm in ("A", "C") and m <= 12) == (split == "source"):
                rows.append(
                    (arm, m, risks[np.searchsorted(dates, m, side="right") - 1])
                )
    table(pd.DataFrame(rows, columns=["arm", "month", "risk"]), split + ".csv", write)
    table(
        pd.DataFrame(steps, columns=["arm", "month", "risk"]),
        split + "_steps.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("split", choices=["source", "reserved"])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    read(a.pdf, a.split, a.write)
