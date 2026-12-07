"""Extract the numerical outcome tables from the primary trials' article XML."""

import argparse
import re
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from forecast import store

ARTICLES = {
    "uk": (
        "PMC5369684.xml",
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5369684/fullTextXML",
        "10.1371/journal.pmed.1002269",
    ),
    "portugal": (
        "portugal.xml",
        "https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.741955/xml/nlm",
        "10.3389/fpsyg.2021.741955",
    ),
    "china": (
        "china.xml",
        "https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2026.1840039/xml/nlm",
        "10.3389/fpsyt.2026.1840039",
    ),
}


def numbers(text):
    return [float(n) for n in re.findall(r"[+-]?\d+(?:\.\d+)?", text.replace("−", "-"))]


def cells(table):
    return [
        [
            " ".join("".join(cell.itertext()).split())
            for cell in row
            if cell.tag in {"td", "th"}
        ]
        for row in table.findall(".//tr")
    ]


def typed_row(table, label):
    return next(r for r in cells(table) if r[0] == label)


def benefit(diff, interval, direction):
    (value,) = numbers(diff)
    bounds = numbers(interval)
    if len(bounds) != 2:
        raise ValueError(f"Cannot read interval {interval}")
    return {"benefit": direction * value, "ci": sorted(direction * b for b in bounds)}


def extract(folder=None):
    tables = {}
    for key, (filename, url, doi) in ARTICLES.items():
        blob = (
            (folder / filename).read_bytes()
            if folder
            else urlopen(url, timeout=60).read()
        )
        document = ET.fromstring(blob)
        if document.findtext('.//article-id[@pub-id-type="doi"]') != doi:
            raise ValueError(f"Unexpected source for {key}")
        tables[key] = document.findall(".//table-wrap")
    results = {}
    for week, idx in [(26, 1), (13, 2)]:
        t = tables["uk"][idx]
        labels = {
            "adas": ("ADAS-Cog", -1),
            "qol": ("QoL-AD", 1),
            "daily_function": ("BADLS [P]", -1),
            "relationship": ("QCPR Total*" if week == 26 else "QCPR total", 1),
        }
        estimates = {}
        for key, (name, direction) in labels.items():
            row = typed_row(t, name)
            estimates[key] = benefit(row[-3], row[-2], direction)
        results[f"uk{week}"] = estimates
    pt = {}
    for key, label in [("adas", "ADAS-Cog"), ("qol", "QoL-AD")]:
        row = typed_row(tables["portugal"][3], label)
        stats = [numbers(cell) for cell in row[1:5]]
        # The SD follows ±. The following interval in this cell is for the pooled change.
        pooled = re.match(r"([\d.]+)\s*\(±\s*([\d.]+)\)", row[5])
        pt[key] = {
            "pre_treat": stats[0],
            "pre_usual": stats[1],
            "post_treat": stats[2],
            "post_usual": stats[3],
            "pooled_change_mean": float(pooled[1]),
            "pooled_change_sd": float(pooled[2]),
        }
    results["portugal13"] = pt
    cn = {}
    for key, idx, rowidx, direction in [
        ("adas", 1, 1, -1),
        ("qol", 2, 1, 1),
        ("daily_function", 2, 3, -1),
    ]:
        table = cells(tables["china"][idx])
        treat, usual = table[rowidx], table[rowidx + 1]
        if "Study Group" not in treat[:2] or "Control Group" not in usual[:2]:
            raise ValueError(f"Unexpected Chinese arm for {key}")
        # In Table 3 the outcome label spans both arms, shifting the control cells by one.
        start = usual.index("Control Group") + (2 if key == "adas" else 1)
        cn[key] = {
            **benefit(treat[5], treat[6], direction),
            "treat": [numbers(c) for c in treat[2:5]],
            "usual": [numbers(c) for c in usual[start : start + 3]],
        }
    results["china14"] = cn
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder", type=Path, help="Use downloaded XML instead of the publisher URLs"
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    store("targets.json", extract(args.folder), args.write)
