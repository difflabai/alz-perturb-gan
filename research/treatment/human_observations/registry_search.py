"""Query public interventional studies for group data, including nonpeak results."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exposure_gaps"))
import fetch

SEARCH = "AREA[HasResults]true AND AREA[StudyType]INTERVENTIONAL AND AREA[OutcomeSearch](Cmax OR peak OR maximum OR pharmacokinetics OR plasma OR serum OR unbound OR trough OR concentration OR cerebrospinal OR epithelial lining)"


def run(directory, roster):
    fetch.FILTER = SEARCH
    with roster.open() as f:
        medicines = {row["key"]: row["name"] for row in csv.DictReader(f)}
    # Include the base drug string as well as anhydrous forms.
    for key, name in medicines.items():
        if name == "docetaxel anhydrous":
            medicines[key] = "docetaxel"
    fetch.fetch(directory, medicines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--table", type=Path, default=ROOT / "roster.csv")
    args = p.parse_args()
    run(args.directory, args.table)
