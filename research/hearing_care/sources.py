"""Read the published ACHIEVE counts and digitize the Baltimore trial figures."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image
from scipy.ndimage import find_objects, label

from score import read

ACHIEVE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11637286.1/"
PILOT_FIGURE = "https://figures.academia-assets.com/71286483/figure_003.jpg"
JAMA_REPRINT = "https://www.ohsu.edu/sites/default/files/2024-04/IM24-Thu-2-Drago-Geri%20Lit%20Update.pdf"


def download(folder, name, url, digest=None):
    path = folder / name
    if not path.exists():
        response = requests.get(url, timeout=40)
        response.raise_for_status()
        path.write_bytes(response.content)
    if digest is not None and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source changed: {name}")
    return path


def achieve(folder):
    supp = download(
        folder,
        "achieve-sup.pdf",
        ACHIEVE + "JGS-72-3784-s001.pdf",
        "d1a926c18f378d1228af9cff210bfeb4dce00ef11ced1f9e7767b0715efe675d",
    )
    table = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "5", "-l", "5", str(supp), "-"], text=True
    )
    visits = read("external")["achieve"]["visits"]
    for printed, expected in [
        ("6 months", read("development")),
        ("Year 1", visits["year_1"]),
        ("Year 2", visits["year_2"]),
        ("Year 3", visits["year_3"]),
    ]:
        line = next(
            line for line in table.splitlines() if line.strip().startswith(printed)
        )
        a, b, c, d = map(int, re.findall(r"(\d+)\s*\(", line))
        assert [b, d] == expected["events"] and [a + b, c + d] == expected["assessed"]
    xml = download(folder, "achieve.xml", ACHIEVE + "PMC11637286.1.xml")
    rows = BeautifulSoup(xml.read_bytes(), "xml").find("table-wrap").find_all("tr")
    result = []
    for phrase in ("No hearing handicap", "Mild or greater handicap"):
        row = next(r for r in rows if phrase in r.get_text(" ", strip=True))
        vals = [
            int(cell.get_text(strip=True).split(" ")[0])
            for cell in row.find_all("td")[2:4]
        ]
        result.append(vals[::-1])
    assert result == [[142, 145], read("external")["achieve"]["baseline_events"]]
    assert (
        np.sum(result, axis=0).tolist()
        == read("external")["achieve"]["baseline_assessed"]
    )


def pilot(folder):
    path = download(
        folder,
        "pilot-fig3.jpg",
        PILOT_FIGURE,
        "6887fab0fc240d6fce9f32ba5a1a93929132577d6b66d5ccb5c5660163a87d64",
    )
    rgb = np.array(Image.open(path).convert("RGB"), dtype=int)
    for arm, channel in (("immediate", 0), ("delayed", 2)):
        mask = (rgb[:, :, channel] - rgb[:, :, 2 - channel] > 55) & (
            rgb[:, :, channel] - rgb[:, :, 1] > 38
        )
        components, _ = label(mask)
        points = []
        for i, box in enumerate(find_objects(components), 1):
            y, x = np.where(components[box] == i)
            if len(y) < 60:
                continue
            x = x.mean() + box[1].start
            y = y.mean() + box[0].start
            if x > 745 and y < 110:
                continue  # legend
            # The series are offset horizontally by a fraction of a score unit.
            baseline = 2 * round((x - 142) / (19.68 * 2))
            change = 2 * round((343.4 - y) / (16.4 * 2))
            points.append([baseline, change])
        assert sorted(points) == read("external")["pilot"][arm]


def hears(folder):
    doc = download(
        folder,
        "lecture.pdf",
        JAMA_REPRINT,
        "c3ab66972a84f0c3a81858495453a77fce84a8c9586d7d345463792dd2f3e676",
    )
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "page"
        subprocess.run(
            ["pdfimages", "-f", "45", "-l", "45", "-png", doc, out], check=True
        )
        image = np.array(Image.open(str(out) + "-001.png").convert("RGB"), dtype=int)
    assert image.shape == (568, 968, 3)
    for i, x in enumerate((511, 382)):
        col = image[225:447, x]
        # Box edges and median in the intervention and control plots.
        y = np.flatnonzero(col.max(axis=1) < 130) + 225
        groups = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)
        values = sorted(round((446 - np.mean(row)) / 7.75) for row in groups)
        assert values == read("external")["hears"]["quartiles"][i], values


def check(folder):
    folder.mkdir(exist_ok=True, parents=True)
    achieve(folder)
    pilot(folder)
    hears(folder)
    print(
        "Verified four ACHIEVE visits and baseline totals, 15 paired pilot scores, and both HEARS box plots."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Reuse downloaded public source documents"
    )
    args = parser.parse_args()
    if args.cache:
        check(args.cache)
    else:
        with TemporaryDirectory() as tmp:
            check(Path(tmp))
