"""Read the labeled bars in KDRAFT Figures 1A and 2A using both public renderings."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6021549.1/"
FILES = {
    "PMC6021549.1.pdf": "8021399fdcdb842802eb25d1c25bfdfea33609f97412b50d0855a10e0b59b311",
    "gr1.jpg": "4d34949d40b74f9dfa5cc5cebd64ba366a8e498578cda406076a2f51f2a4213b",
    "gr2.jpg": "10f905a93fe61c1b5bc1cf32d6a1ef20459efca83c1c93afcbf9361a89c50740",
}
DIARY_ORDER = [14, 1, 5, 6, 8, 10, 13, 11, 15, 7]
GAIN_ORDER = [5, 15, 7, 10, 11, 14, 6, 13, 1, 8]


def table(frame, name, write):
    content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise AssertionError(name)


def figures(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = cache / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=30) as r:
                data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(name)
        if not path.exists():
            path.write_bytes(data)
    for page, n in [(5, 1), (7, 2)]:
        subprocess.run(
            [
                "pdfimages",
                "-f",
                str(page),
                "-l",
                str(page),
                "-j",
                str(cache / "PMC6021549.1.pdf"),
                str(cache / f"raw{n}"),
            ],
            check=True,
        )


def bars(path, diary):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=int)
    scale = a.shape[1] / (1279 if diary else 1694)
    result = []
    for i in range(10):
        x = round((152 + 115 * i if diary else 118 + 68.8 * i) * scale)
        y = round((732 if diary else 381) * scale)
        ink = a[:, x].min(axis=1) < (175 if diary else 160)
        top = bottom = y
        while ink[top - 1]:
            top -= 1
        if diary:
            # Top outline midpoint; the 0–100 axis runs from y=738 to 58.
            result.append((738 - top / scale - 2) * 100 / 680)
        else:
            while ink[bottom + 1]:
                bottom += 1
            extent = y - top if y - top >= bottom - y else y - bottom
            result.append(round(extent / (27.5 * scale)))
    return pd.Series(result, index=DIARY_ORDER if diary else GAIN_ORDER)


def extract(cache):
    figures(cache)
    d = pd.DataFrame(index=pd.Index(sorted(DIARY_ORDER), name="subject"))
    for col, n in [("diary_pct", 1), ("gain", 2)]:
        d[col] = bars(cache / f"raw{n}-000.jpg", n == 1)
        d[col + "_journal"] = bars(cache / f"gr{n}.jpg", n == 1)
    assert abs(d.diary_pct - d.diary_pct_journal).max() < 0.25
    assert d.gain.eq(d.gain_journal).all() and d.gain.sum() == 41
    assert abs(d.diary_pct.mean() - 60.6) < 0.2
    d["fold"] = np.arange(len(d)) % 5
    return d


def training(d, fold):
    g = d.loc[d.fold != fold, ["diary_pct", "gain"]]
    ids = g.index.to_numpy(dtype="<i8")
    raw = g.to_numpy(dtype="<f8")
    return raw, {
        "participant": ids,
        "input_sha256": np.array(
            hashlib.sha256(ids.tobytes() + raw.tobytes()).hexdigest()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    table(extract(a.cache).reset_index(), "paired.csv", a.write)
