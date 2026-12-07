"""Extract published human lithium assay values with their worksheet cell addresses."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09335-x/MediaObjects/41586_2025_9335_MOESM21_ESM.xlsx"
DIGEST = "da8fdf3661935c44a6c5d4e9deb5c525add9610271b8e00d4ca8b55273229a8d"
PANELS = {
    "development": ("Figure 1", "WXY", ("NCI", "MCI", "AD"), (177, 66, 105)),
    "external": ("Figure 1", ("AH", "AI"), ("NCI", "AD"), (22, 21)),
    "serum": (
        "Extended Data Figure 1",
        ("Z", "AA", "AB"),
        ("NCI", "MCI", "AD"),
        (141, 62, 101),
    ),
    "ratio": ("Figure 1", "LMN", ("NCI", "MCI", "AD"), (133, 58, 94)),
}


def extract(book, panel):
    sheet, columns, groups, expected = PANELS[panel]
    ws = book[sheet]
    rows = []
    for col, label, count in zip(columns, groups, expected, strict=True):
        assert ws[f"{col}4"].value == label
        cells = list(ws[col][4 : 4 + count])
        if len(cells) != count or any(
            not isinstance(c.value, (int, float)) or c.value <= 0 for c in cells
        ):
            raise ValueError(f"Unexpected data range for {sheet}/{col}: {len(cells)}")
        rows.extend((label, c.coordinate, c.value) for c in cells)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["diagnosis", "cell", "value"])
    writer.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not args.workbook.exists():
        with urlopen(URL, timeout=40) as r:
            args.workbook.write_bytes(r.read())
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == DIGEST
    book = load_workbook(args.workbook, data_only=True)
    for panel in ["development"] if args.development_only else PANELS:
        output = ROOT / f"{panel}.csv"
        data = extract(book, panel)
        if args.write:
            output.write_text(data)
        else:
            assert output.read_text() == data
