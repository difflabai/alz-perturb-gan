"""Read the numeric arm data from Appendix F Table 4 of the 2024 USPSTF review."""

import csv
import hashlib
import re
import sys
from pathlib import Path

import pdfplumber

source = Path(sys.argv[1])
if (
    hashlib.sha256(source.read_bytes()).hexdigest()
    != "16115bc1c28de8ab3f3165b18829a8e88a4937f8550d3cb2e5ce81c0328b116d"
):
    raise ValueError("unexpected source PDF")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "trial",
        "pdf_page",
        "months",
        "active_n",
        "control_n",
        "active_falls",
        "control_falls",
        "active_rate",
        "control_rate",
    ]
)
with pdfplumber.open(source) as report:
    for page in (220, 221):
        for row in report.pages[page - 1].extract_table()[2:]:
            if row[0]:
                match = re.fullmatch(
                    r"(.+?)[,\s]+((?:19|20)\d\d)\d+", " ".join(row[0].split())
                )
                trial = match[1].replace(" ", "-").lower() + "-" + match[2]
            if row[1]:
                months = int(row[1])

            def events(cell):
                match = re.fullmatch(r"(NR|\d+)(?: \(([\d.]+)\))?", cell)
                return ("" if match[1] == "NR" else match[1], match[2] or "")

            active, control = events(row[4]), events(row[7])
            writer.writerow(
                [
                    trial,
                    page,
                    months,
                    row[2],
                    row[3],
                    active[0],
                    control[0],
                    active[1],
                    control[1],
                ]
            )
