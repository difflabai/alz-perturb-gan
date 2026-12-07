"""Extract the held-out reporter potencies from the preregistered source sheets."""

import argparse
from pathlib import Path

from source import ROOT, STATINS, well, workbook, write_csv


def extract(w):
    replicate = []
    for r in w.worksheets[1].iter_rows(min_row=3, values_only=True):
        name = r[1].strip()
        if name.lower() in STATINS:
            replicate.append(
                {
                    "name": name,
                    "well": well(r[0]),
                    "ec50_uM": r[2],
                    "a": r[3],
                    "b": r[4],
                    "c": r[5],
                }
            )
    normalized = []
    for r in w.worksheets[2].iter_rows(min_row=4, values_only=True):
        name = r[0].strip()
        if not name:
            continue
        passed = bool(
            isinstance(r[4], (float, int))
            and r[4] > 0
            and isinstance(r[6], (float, int))
            and r[6] >= 0.8
            and r[5] > 0
        )
        normalized.append(
            {
                "name": name,
                "raw_ec50": r[1],
                "raw_slope": r[2],
                "raw_r2": r[3],
                "per_cell_ec50": r[4],
                "per_cell_slope": r[5],
                "per_cell_r2": r[6],
                "passes_fit_rule": int(passed),
            }
        )
    assert len(replicate) == 7 and len(normalized) == 17
    return {
        "s2_statins.csv": write_csv(replicate),
        "s3_per_cell.csv": write_csv(normalized),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xlsx", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for filename, data in extract(workbook(args.xlsx)).items():
        dest = ROOT / filename
        if args.write:
            dest.write_text(data)
        else:
            assert data == dest.read_text()
    print("Verified all seven withheld S2 potencies and all 17 S3 preparations.")
