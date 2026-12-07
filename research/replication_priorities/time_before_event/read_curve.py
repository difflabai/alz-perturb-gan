"""Read a fixed clinical survival plot and check the published numerical transcription."""

import argparse
import hashlib
import io
import json
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent


class FigureLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.images.append(dict(attrs).get("src", ""))


def download(spec):
    with urlopen(spec["source_url"], timeout=45) as response:
        source = response.read()
    if "pdf_sha256" in spec:
        if hashlib.sha256(source).hexdigest() != spec["pdf_sha256"]:
            raise ValueError("Label PDF digest differs")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "label.pdf").write_bytes(source)
            subprocess.run(
                [
                    "pdfimages",
                    "-j",
                    "-f",
                    "27",
                    "-l",
                    "27",
                    str(path / "label.pdf"),
                    str(path / "page"),
                ],
                check=True,
            )
            return (path / "page-000.jpg").read_bytes()
    links = FigureLinks()
    links.feed(source.decode())
    matches = {u for u in links.images if spec["image_token"] in u}
    if len(matches) != 1:
        raise ValueError("Expected one published figure")
    with urlopen(matches.pop(), timeout=45) as response:
        return response.read()


def trace(image, spec, stop):
    x0, x1, xt = spec["x_axis"]
    y0, y1, yt = spec["y_axis"]
    end = x0 + (x1 - x0) * stop / xt
    cols = np.arange(int(np.ceil(x0)), int(np.floor(end)) + 1)
    gray = spec["active_trace"] == "gray"
    # The grayscale hip-fracture panel has two nearly overlapping traces at the
    # bottom of a much taller axis. This strip excludes its key and frame.
    top, bottom = (210, 277) if gray else (int(np.floor(y1)) - 1, int(np.ceil(y0)) + 1)
    px = np.asarray(image.convert("RGB"), dtype=int)[top : bottom + 1]
    r, g, b = px.transpose(2, 0, 1)
    if gray:
        dark = (r + g + b) < 3 * 150
        paths = [[], []]
        for x in cols:
            # Pool adjacent columns so the dotted placebo line is represented.
            lo = max(int(np.ceil(x0)) + 2, x - 3)
            hi = min(cols[-1], x + 3)
            rows = np.nonzero(dark[:, lo : hi + 1])[0] + top
            if len(rows):
                paths[0].append(np.quantile(rows, 0.84))
                paths[1].append(np.quantile(rows, 0.16))
            else:
                paths[0].append(np.nan)
                paths[1].append(np.nan)
    else:
        orange = (r > g + 25) & (g > b + 25)
        blue = (b > r + 16) & (g > r + 12)
        masks = (orange, blue) if spec["active_trace"] == "orange" else (blue, orange)
        paths = []
        for mask in masks:
            ys = []
            for x in cols:
                hits = np.flatnonzero(mask[:, x])
                ys.append(top + np.median(hits) if len(hits) else np.nan)
            paths.append(ys)
    result = []
    for i, path in enumerate(paths):
        ys = np.asarray(path)
        good = np.flatnonzero(np.isfinite(ys))
        if not len(good):
            raise ValueError("No curve pixels")
        if not gray and good[0] > 0:
            # The other colored line can obscure the common initial plateau.
            other = np.asarray(paths[1 - i])
            ys[: good[0]] = other[: good[0]]
        good = np.flatnonzero(np.isfinite(ys))
        y = np.interp(cols, cols[good], ys[good])
        v = np.clip((y0 - y) * yt / (y0 - y1), 0, 1)
        s = (1 - v) if spec["incidence"] else v
        result.append(np.minimum.accumulate(s))
    return cols, result


def samples(image, spec, times, stop):
    cols, paths = trace(image, spec, stop)
    x0, x1, xt = spec["x_axis"]
    x = x0 + (x1 - x0) * times / xt
    out = pd.DataFrame({"time": times})
    for arm, p in zip(("active", "control"), paths, strict=True):
        q = np.interp(x, cols, p)
        q[times == 0] = 1
        out[arm] = q
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["early", "later", "dense"])
    cli.add_argument(
        "--image", type=Path, help="Local figure image with the pinned digest"
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    spec = json.loads((HERE / "design.json").read_text())
    raw = args.image.read_bytes() if args.image else download(spec)
    if hashlib.sha256(raw).hexdigest() != spec["image_sha256"]:
        raise ValueError("Published figure digest differs")
    h = spec["horizon"]
    times = np.linspace(0, h, 257 if args.phase == "dense" else 65)
    if args.phase == "early":
        times = times[:33]
    if args.phase == "later":
        times = times[33:]
    with Image.open(io.BytesIO(raw)) as image:
        out = samples(image, spec, times, h / 2 if args.phase == "early" else h)
    path = HERE / (args.phase + ".csv")
    result = out.to_csv(index=False, float_format="%.10f")
    if args.write:
        path.write_text(result)
    elif path.read_text() != result:
        raise ValueError(f"{path.name} differs from figure")


if __name__ == "__main__":
    main()
