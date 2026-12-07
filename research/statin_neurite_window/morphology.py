"""Recover approximate Figure 3 bar heights from two public renderings."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13119319.1/"
PDF = "PMC13119319.1.pdf"
JPEG = "nihpp-2026.02.23.707492v1-f0003.jpg"
PANEL = {
    "N": [
        "vehicle",
        *[
            f"{drug}_{dose}uM"
            for drug in ("cerivastatin", "simvastatin", "pravastatin")
            for dose in ("0.1", "1", "10")
        ],
    ],
    "O": [
        "control_outgrowth",
        "cerivastatin_outgrowth",
        "control_branches",
        "cerivastatin_branches",
    ],
    "P": ["starved", "cerivastatin_0.01uM", "cerivastatin_0.1uM", "cerivastatin_1uM"],
}
# Coordinates in each source bitmap: zero tick, top tick, top-axis value and bar centres.
SCALES = {
    "pdf": {
        "N": (1552, 1343, 1500, [181, 217, 253, 289, 325, 361, 396, 432, 468, 504]),
        "O": (1555, 1347, 2, [716, 762, 924, 970]),
        "P": (1554, 1347, 150, [1180, 1215, 1250, 1285]),
    },
    "xml": {
        "N": (795, 687, 1500, [84, 103, 122, 141, 159, 177, 196, 214, 232, 251]),
        "O": (796, 689, 2, [360, 384, 466, 490]),
        "P": (796, 689, 150, [599, 617, 634, 652]),
    },
}


def source(name, cache, digest):
    if cache:
        data = (cache / ("paper.pdf" if name == PDF else name)).read_bytes()
    else:
        with urlopen(BASE + name, timeout=60) as stream:
            data = stream.read()
    assert hashlib.sha256(data).hexdigest() == digest
    return data


def measure(image, variant):
    pixels = np.array(image.convert("RGB"))
    radius, run = (8, 8) if variant == "pdf" else (3, 4)
    out = {}
    for panel, (zero, top, maximum, centres) in SCALES[variant].items():
        values = {}
        for label, x in zip(PANEL[panel], centres, strict=True):
            # Identify a solid bar across its interior, excluding isolated points and error bars.
            cols = pixels[top:zero, x - radius : x + radius + 1]
            body = (cols.min(axis=2) < 220).mean(axis=1) > 0.8
            edge = next(
                i + top for i in range(len(body) - run + 1) if body[i : i + run].all()
            )
            values[label] = round(maximum * (zero - edge) / (zero - top), 3)
        out[panel] = values
    return out


def read(cache):
    pdf = source(
        PDF, cache, "13fa3e244a5e52c595bc4dc2d753b64bfbb004639eeac2b850873ddf13df321f"
    )
    jpeg = source(
        JPEG, cache, "45f70ae42c9cad4b0f761c67eda4b10bc73d8eeb0b462523e23079aa6ca1411a"
    )
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "paper.pdf").write_bytes(pdf)
        subprocess.run(
            [
                "pdfimages",
                "-f",
                "23",
                "-l",
                "23",
                "-j",
                str(tmp / "paper.pdf"),
                str(tmp / "figure"),
            ],
            check=True,
        )
        high = measure(Image.open(tmp / "figure-000.jpg"), "pdf")
    low = measure(Image.open(io.BytesIO(jpeg)), "xml")
    for panel, labels in PANEL.items():
        for key in labels:
            assert abs(high[panel][key] / low[panel][key] - 1) < 0.06
    return {"embedded_pdf": high, "standalone_figure": low}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = json.dumps(read(args.cache), indent=2) + "\n"
    path = ROOT / "morphology.json"
    if args.write:
        path.write_text(data)
    else:
        assert data == path.read_text()
    print("Reproduced 18 approximate bar heights from both renderings of Figure 3.")
