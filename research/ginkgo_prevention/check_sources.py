"""Verify the archived annual counts against the published trial tables."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from data import ARMS, ROOT


def page(path, n):
    return subprocess.check_output(
        ["pdftotext", "-layout", "-f", str(n), "-l", str(n), str(path), "-"], text=True
    )


def counts(trial):
    return json.loads((ROOT / "sources" / f"{trial}.json").read_text())["arms"]


def check(folder):
    for fname, expected in [
        (
            "guidage-table.pdf",
            "2be07b402539417c91ead92f1ff8c5ad2a309e5250cd6759f7ccc5601caec5e2",
        ),
        ("gem.pdf", "64102ef13e8eceb302cbd201a8bd0c03cc7fd13f6d98761414232477e0871d42"),
        ("gem.xml", "e3f60b8856aafb438d552c0bf9beec6d13ff1a49002e60bf3e9a816a4a088345"),
    ]:
        if hashlib.sha256((folder / fname).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch: {fname}")
    guid = counts("guidage")
    rows = re.findall(
        r"année [1-5]\s+(\d+)\s+\((\d+)\)\s+[\d.]+\s+(\d+)\s+\((\d+)\)",
        page(folder / "guidage-table.pdf", 16),
    )
    if len(rows) != 5:
        raise ValueError("Expected five French annual rows")
    for arm, ei, ri in (("placebo", 2, 3), ("ginkgo", 0, 1)):
        if [int(r[ei]) for r in rows] != guid[arm]["first_diagnoses"] or [
            int(r[ri]) for r in rows
        ] != guid[arm]["at_risk"][:5]:
            raise ValueError("GuidAge annual counts differ")
    us = counts("gem")
    raw = page(folder / "gem.pdf", 7).split("No. at risk")[-1]
    for arm, name in zip(ARMS, ("Placebo", "G biloba"), strict=True):
        matches = re.findall(
            rf"^\s*{name}\s+((?:\d+\s+){{6,7}}\d+)\b", raw, re.MULTILINE
        )
        if len(matches) != 2:
            raise ValueError("Expected two GEM rows per arm")
        for row, kind in zip(matches, ("at_risk", "first_diagnoses"), strict=True):
            if list(map(int, row.split())) != us[arm][kind]:
                raise ValueError("GEM figure counts differ")
    jats = ElementTree.parse(folder / "gem.xml")
    for table, label, field in (
        ("T2", "All dementia", "all_period_primary"),
        ("T2", "Total Alzheimer dementia", "all_period_alzheimer_including_mixed"),
        ("T3", "Death", "deaths"),
        ("T3", "Hemorrhagic", "hemorrhagic_stroke"),
    ):
        (cells,) = [
            list(r)
            for r in jats.findall(f".//table-wrap[@id='{table}']/table/tbody/tr")
            if "".join(r[0].itertext()).strip() == label
        ]
        for cell, arm in zip(cells[1:3], ARMS, strict=True):
            txt = "".join(cell.itertext())
            n = re.search(r"\((\d+)\)", txt)[1] if table == "T2" else txt.split()[0]
            if int(n) != us[arm][field]:
                raise ValueError(f"GEM {label} counts differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
    print("Verified annual risk sets, recorded diagnoses and GEM full-period counts")
