"""Read HOPE4MCI Table 2 and count each half-point score in Supplementary Figure S2."""

import argparse
import hashlib
import io
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.signal import find_peaks
from study import record

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10865488.1/"
ASSETS = {
    "hope": (
        "PMC10865488.1.xml",
        "9ba4d86bc32e08eca11d3fa489c45ab46b932959d029c6a69514da3ed309e55e",
    ),
    "hope-suppl": (
        "TRC2-10-e12446-s002.docx",
        "9ef0b6d3b8b406888310b8d7625835780d0c9e5350f3a0004d72f28494b71bfe",
    ),
}


def source(name, folder):
    suffix, sha = ASSETS[name]
    if folder:
        raw = (folder / name).read_bytes()
    else:
        with urlopen(BASE + suffix, timeout=45) as res:
            raw = res.read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Source changed at {name}")
    return raw


def panels(supplement):
    with zipfile.ZipFile(io.BytesIO(supplement)) as z:
        emf = z.read("word/media/image2.emf")
    offset = 0
    while offset < len(emf):
        kind, size = struct.unpack_from("<II", emf, offset)
        if size < 8 or offset + size > len(emf):
            raise ValueError("Invalid EMF record")
        d = emf[offset : offset + size]
        offset += size
        if kind != 114:
            continue  # EMR_ALPHABLEND holds each panel's bitmap.
        info, _, pixels, length = struct.unpack_from("<4I", d, 84)
        _, width, height, planes, bits = struct.unpack_from("<IiiHH", d, info)
        if planes != 1 or bits != 32:
            raise ValueError("Unexpected DIB encoding")
        bgra = np.frombuffer(d[pixels : pixels + length], dtype=np.uint8).reshape(
            abs(height), width, 4
        )
        if height > 0:
            bgra = bgra[::-1]
        # Color planes are already premultiplied by alpha.
        yield (bgra[:, :, [2, 1, 0]].astype(int) + 255 - bgra[:, :, 3:4]).clip(0, 255)


def histogram(rgb, overall, drug):
    mask = (
        (rgb[:, :, 2 - 2 * drug] > 160)
        & (rgb[:, :, 2 * drug] < 110)
        & (rgb[:, :, 1] < 150)
    )
    result = {}
    for h in range(-8, 17):
        v = h / 2
        y = round((549.8 if overall else 545.5) - 50.2 * v)
        # Mean bars interrupt some markers, while the most crowded row has
        # adjacent markers. Count both total colored width and intensity peaks.
        support = np.flatnonzero(mask[y - 10 : y + 11, 180:1010].any(axis=0))
        segments = np.split(support, np.flatnonzero(np.diff(support) > 1) + 1)
        width_count = sum(round(len(s) / 17.7) for s in segments)
        profile = (
            mask[y - 8 : y + 9, 180:1010]
            * (np.abs(np.arange(-8, 9))[:, None] / 5 + 0.3)
        ).sum(axis=0)
        peaks, _ = find_peaks(profile, distance=13, prominence=1.8, height=5)
        n = max(width_count, len(peaks))
        if n:
            result[str(v)] = n
    return result


def secondary(supplement):
    with zipfile.ZipFile(io.BytesIO(supplement)) as z:
        doc = ET.fromstring(z.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    tables = doc.findall(".//w:tbl", ns)
    result = {}
    for table, names, totals in [
        (tables[1], ["overall"], [81, 83]),
        (tables[2], ["noncarrier", "carrier"], [26, 37, 54, 45]),
    ]:
        rows = [
            [
                "".join(t.text or "" for t in c.findall(".//w:t", ns))
                for c in row.findall("w:tc", ns)
            ]
            for row in table.findall("w:tr", ns)
        ]
        for endpoint in ["FAQ", "MMSE"]:
            idx = next(i for i, r in enumerate(rows) if f"78 in {endpoint}" in r[0])
            values = []
            for total, cell in zip(totals, rows[idx + 1][1:], strict=True):
                m = re.fullmatch(
                    r"\s*(-?[\d.]+)\s*\(([\d.]+)\)\s*(\d+)\s*\(.*?%\)\s*", cell
                )
                mean, sd, missing = m.groups()
                values.append(
                    {"mean": float(mean), "sd": float(sd), "n": total - int(missing)}
                )
            for j, name in enumerate(names):
                result.setdefault(name, {})[endpoint] = {
                    "drug": values[2 * j],
                    "placebo": values[2 * j + 1],
                }
    return result


def extract(folder):
    root = ET.fromstring(source("hope", folder))
    cells = root.findall(".//table-wrap[@id='trc212446-tbl-0002']//tbody/tr")[
        -1
    ].findall("td")[1:]
    moments = []
    for c in cells:
        m = re.findall(r"([0-9.]+)\s*\(([0-9.]+)%?\)", " ".join(c.itertext()))
        (mean, sd), (missing, _) = m
        moments.append((float(mean), float(sd), int(missing)))
    supplement = source("hope-suppl", folder)
    figures = list(panels(supplement))
    assert len(figures) == 3
    groups = {}
    for group, fig, totals, indices in zip(
        ["noncarrier", "carrier", "overall"],
        figures,
        [(37, 26), (45, 54), (83, 81)],
        [(4, 1), (5, 2), (3, 0)],
        strict=True,
    ):
        groups[group] = {}
        for idx, (arm, total, col) in enumerate(
            zip(["placebo", "drug"], totals, indices, strict=True)
        ):
            hist = histogram(fig, group == "overall", idx)
            x = np.repeat([float(k) for k in hist], list(hist.values()))
            mean, sd, missing = moments[col]
            assert (len(x), round(x.mean(), 2), round(x.std(ddof=1), 2)) == (
                total - missing,
                mean,
                sd,
            )
            groups[group][arm] = {
                "assigned": total,
                "missing": missing,
                "histogram": hist,
                "mean": mean,
                "sd": sd,
            }
    # Panels duplicate participants. Recover the single untyped score in each arm.
    unknown = {}
    for arm in ("placebo", "drug"):
        counts = Counter(groups["overall"][arm]["histogram"])
        for group in ("carrier", "noncarrier"):
            counts.subtract(groups[group][arm]["histogram"])
        assert counts.total() == 1 and min(counts.values()) >= 0
        unknown[arm] = float(next(k for k, v in counts.items() if v))
    return {
        "figure_S2": groups,
        "untyped_change": unknown,
        "secondary_moments": secondary(supplement),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record("hope_scores.json", extract(a.folder), a.write)
