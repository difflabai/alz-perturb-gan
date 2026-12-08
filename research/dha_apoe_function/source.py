"""Recover CSF observations from the pilot's vector plot and the published lipid table."""

import argparse
import csv
import hashlib
import io
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parent
HOST = "https://pmc-oa-opendata.s3.amazonaws.com/"
PILOT = "PMC7502665.1"
PREVENT = "PMC13347776.1"
GROUPS = ("placebo_negative", "placebo_positive", "dha_negative", "dha_positive")


def fetch(study, file, sha, cache=None):
    if cache:
        data = (cache / study / file).read_bytes()
    else:
        with urlopen(HOST + study + "/" + file, timeout=30) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(file)
    return data


def save(name, rows, write):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = ROOT / name
    if write:
        path.write_text(f.getvalue())
    else:
        assert path.read_text() == f.getvalue(), name


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def word_tables(data):
    x = etree.fromstring(ZipFile(io.BytesIO(data)).read("word/document.xml"))
    return [
        [
            [
                " ".join("".join(c.xpath('.//*[local-name()="t"]/text()')).split())
                for c in r.xpath('./*[local-name()="tc"]')
            ]
            for r in t.xpath('./*[local-name()="tr"]')
        ]
        for t in x.xpath('//*[local-name()="tbl"]')
    ]


def points(cache):
    data = fetch(
        PILOT,
        PILOT + ".pdf",
        "33a53f9aab11e290d0c0afe836fa00005d6b8cb354566aeeca7b35699aa335de",
        cache,
    )
    with tempfile.TemporaryDirectory() as d:
        pdf = Path(d) / "pilot.pdf"
        svg = Path(d) / "panel.svg"
        pdf.write_bytes(data)
        subprocess.run(
            ["pdftocairo", "-f", "5", "-l", "5", "-svg", str(pdf), str(svg)], check=True
        )
        root = etree.parse(svg)
    groups = [[] for _ in GROUPS]
    ticks = []
    for p in root.xpath('//*[local-name()="path" and @transform]'):
        m = list(map(float, p.get("transform")[7:-1].split(",")))
        x, y = m[-2:]
        if 72.5 < x < 72.6 and 70 < y < 171 and p.get("d").count("L") == 1:
            ticks.append(y)
        if (
            p.get("stroke-width") != "0.75"
            or p.get("d").count("C") != 4
            or not 70 < y < 170
        ):
            continue
        for i, center in enumerate((91.7, 122.2, 161.7, 192.1)):
            if abs(x - center) < 1:
                groups[i].append((x, y))
    assert [len(a) for a in groups] == [7, 6, 6, 7] and len(ticks) == 6
    ticks = sorted(ticks, reverse=True)
    scale = (ticks[0] - ticks[5]) / 0.25
    zero = ticks[2]
    return [
        {
            "group": g,
            "plot_index": i + 1,
            "svg_x": x,
            "svg_y": y,
            "csf_dha_change_ug_ml": (zero - y) / scale,
        }
        for g, vals in zip(GROUPS, groups, strict=True)
        for i, (x, y) in enumerate(sorted(vals, key=lambda a: a[1]))
    ]


def lipids(cache):
    doc = fetch(
        PILOT,
        "mmc2.docx",
        "b44055b1b0c588185db12e05492b6dfb5ee75c1d7f339d5431d2e4eba4eea1c3",
        cache,
    )
    tables = word_tables(doc)
    out = []
    for matrix, base, change in [("csf", 5, 7), ("plasma", 6, 8)]:
        for j, arm in enumerate(("placebo", "dha"), 1):
            vals = {}
            for fatty, label in (("C22:6n-3 (DHA)", "dha"), ("C20:4n-6 (AA)", "aa")):
                for index, phase in ((base, "base"), (change, "change")):
                    (row,) = [r for r in tables[index] if r[0] == fatty]
                    vals[label + "_" + phase] = float(row[j].split()[0])
            d, a, dc, ac = [
                vals[k] for k in ("dha_base", "aa_base", "dha_change", "aa_change")
            ]
            out.append(
                dict(
                    matrix=matrix,
                    arm=arm,
                    **vals,
                    ratio_change=(d + dc) / (a + ac) - d / a,
                    stable_aa_ratio_change=dc / a,
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    save("pilot_points.csv", points(args.cache), args.write)
    save("lipid_forecasts.csv", lipids(args.cache), args.write)
