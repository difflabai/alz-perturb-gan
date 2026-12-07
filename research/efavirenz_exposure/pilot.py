"""Read the integer MoCA bars from the published Alzheimer pilot's Figure 1."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from source import record

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9797897.2/PMC9797897.2.pdf"
SHA = "cdfc603a67b5ce63b26b51e949e225cfb5bdac161a60ef912f34f3a6b01a6144"


def extract(data):
    import cv2
    import numpy as np

    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected pilot PDF")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "pilot.pdf"
        path.write_bytes(data)
        subprocess.run(
            [
                "pdfimages",
                "-f",
                "5",
                "-l",
                "5",
                "-png",
                str(path),
                str(path.parent / "bars"),
            ],
            check=True,
        )
        image = cv2.imread(str(path.parent / "bars-000.png"), cv2.IMREAD_GRAYSCALE)
    if image.shape != (1731, 1946):
        raise ValueError("Wrong figure dimensions")

    def value(top, bottom, col):
        dark = np.flatnonzero(image[top : bottom - 4, col] < 180)
        if not len(dark):
            return None
        v = 30 * (bottom - top - int(dark[0])) / (bottom - top)
        if abs(v - round(v)) > 0.3:
            raise ValueError("Ambiguous bar height")
        return round(v)

    rows = []
    for subject, dose, top, bottom, left, right in [
        ("502-204", 0, 210, 438, 1890, 1918),
        ("502-201", 50, 552, 780, 1887, 1914),
        ("502-207", 50, 849, 1078, 1888, 1914),
        ("501-110", 200, 1203, 1431, 1888, 1914),
        ("502-202", 200, 1495, 1723, 1888, 1914),
    ]:
        rows.append(
            {
                "participant": subject,
                "mg_daily": dose,
                "baseline": value(top, bottom, left),
                "week20": value(top, bottom, right),
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.pdf:
        data = a.pdf.read_bytes()
    else:
        with urlopen(URL, timeout=30) as r:
            data = r.read()
    record("pilot_moca.json", extract(data), a.write)
