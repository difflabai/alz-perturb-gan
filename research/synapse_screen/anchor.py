"""Check the independent low-concentration neuronal assay and the human trial anchor."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pandas as pd
from lxml import etree

from source import save_table

HASHES = {
    "PMC11633364.1.pdf": "6e11a3a5ecbd25bfc0f32948053e0289375e72664380340ceb4947601ee246eb",
    "PMC11633364.1.xml": "77c76cbc949e7d23a3f45d83d304a047676b196e26acb88738a5848b85fb22c8",
    "PMC4396171.1.xml": "2b84845329b46569d8fddb912da89bbce83710dcd9752bb2a0d9816e7b21b003",
    "PMC6646979.1.xml": "31e1ccbc33baa90bc9471db53e9c3861ef9a25e9f1efaa6d7eaabb607b90169d",
}


def artifact(cache, name):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists():
        bucket = "https://pmc-oa-opendata.s3.amazonaws.com"
        with urlopen(
            f"{bucket}/{name.rsplit('.', 1)[0]}/{name}", timeout=45
        ) as response:
            payload = response.read()
        assert hashlib.sha256(payload).hexdigest() == HASHES[name]
        path.write_bytes(payload)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[name]
    return path


def clinical(cache):
    def txt(pmc):
        a = etree.parse(str(artifact(cache, pmc + ".1.xml")))
        return " ".join(
            " ".join("".join(n.itertext()).split()) for n in a.xpath("//body//p")
        )

    cells = txt("PMC11633364")
    assert "10 nM saracatinib" in cells and "saracatinib, n = 9" in cells
    pk = txt("PMC4396171")
    for interval in ("0.9 to 2.2 nM", "2.1 to 8.3 nM", "2.5 to 14.0 nM"):
        assert interval in pk
    trial = txt("PMC6646979")
    assert all(
        s in trial
        for s in (
            "4.3 [2.5]nM",
            "21 (26.6%)",
            "11 (13.8%)",
            "7.26 (95% CI",
            "6.14; 95% CI",
            "9.49 (95% CI",
            "7.64; 95% CI",
        )
    )
    frame = pd.DataFrame(
        [
            ("CSF at week 52, nM", 4.3, np.nan, np.nan),
            ("ADAS-Cog11 change", 7.26, 6.14, 0.39),
            ("ADCS-ADL change", -9.49, -7.64, 0.29),
            ("CDR-SB change", 1.95, 1.47, 0.23),
            (
                "early treatment discontinuation, %",
                100 * 21 / 79,
                100 * 11 / 80,
                np.nan,
            ),
            ("gastrointestinal adverse events, %", 100 * 38 / 79, 100 * 23 / 80, 0.02),
        ],
        columns=["measure", "saracatinib", "placebo", "reported_p"],
    )
    tree = etree.parse(str(artifact(cache, "PMC6646979.1.xml")))
    gi = tree.xpath('//tr[td[contains(.,"Gastrointestinal disorders")]]/td')
    assert ["".join(n.itertext()).strip() for n in gi][1:3] == [
        "38 (48.1)",
        "23 (28.8)",
    ]
    return frame


def electrical(cache):
    pdf = artifact(cache, "PMC11633364.1.pdf")
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page"
        subprocess.run(
            ["pdfimages", "-f", "12", "-l", "12", "-png", str(pdf), str(prefix)],
            check=True,
        )
        image = cv2.imread(str(prefix.with_name("page-000.png")), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (2493, 1918)
    # Coordinates are expressed on the 767-pixel-wide published Figure 3 JPEG.
    scale = image.shape[1] / 767
    segments = (
        cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(image)[0][:, 0, :]
        / scale
    )
    x1, y1, x2, y2 = segments.T
    panels = [
        (
            "sodium_current",
            "pA",
            557,
            319,
            6000,
            [126, 147, 210, 294],
            [487, 540, 500, 468],
        ),
        (
            "potassium_current",
            "pA",
            555,
            341,
            4000,
            [525, 545.5, 607, 689],
            [470, 536, 465, 480],
        ),
        (
            "burst_duration",
            "ms",
            908,
            657,
            2,
            [124, 145, 211, 299],
            [870, 899, 825, 872],
        ),
        (
            "burst_amplitude",
            "mV",
            903,
            665,
            100,
            [532, 553, 617, 701.5],
            [780, 894, 786, 776],
        ),
    ]
    result = []
    for measure, unit, base, top, maximum, centers, manual in panels:
        vals = []
        for x, reading in zip(centers, manual):
            # Find the longest outside edge of the bar connected to the horizontal axis.
            dx = np.abs((x1 + x2) / 2 - x)
            keep = (
                (dx > 5)
                & (dx < 8.6)
                & (abs(x1 - x2) < 1)
                & (np.abs(np.maximum(y1, y2) - base) < 2.7)
                & (np.minimum(y1, y2) > top)
                & (np.abs(y2 - y1) > 3.5)
            )
            edge = np.min(np.minimum(y1[keep], y2[keep]))
            assert abs(edge - reading) < 2.6, (measure, x, edge, reading)
            vals.append((base - edge) * maximum / (base - top))
        scramble, injury, treated, alone = vals
        result.append(
            {
                "measure": measure,
                "unit": unit,
                "scrambled_control": scramble,
                "challenge": injury,
                "challenge_plus_10nM": treated,
                "drug_alone_10nM": alone,
                "fraction_of_control_gap": (treated - injury) / (scramble - injury),
            }
        )
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save_table(clinical(a.cache), "clinical.csv", a.write)
    save_table(electrical(a.cache), "electrical.csv", a.write)
