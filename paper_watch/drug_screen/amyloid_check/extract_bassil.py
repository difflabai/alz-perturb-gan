"""Extract Bassil Tables S1--S3 without substituting values for unreported doses."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pdfplumber

HERE = Path(__file__).resolve().parent
DIGEST = "e6365af1feeb6c029d45604d35a86043737df0f63f92421b53d3094d4cb7a3fe"


def clean_name(text):
    return " ".join(text.split()).replace("- ", "-")


def extract(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original Bassil supplementary PDF")
    library, effects = [], []
    current = None
    with pdfplumber.open(source) as document:
        for page in document.pages[16:]:
            for table in page.extract_tables():
                width = len(table[0])
                # The library on pages 17--21 precedes the double-culture outcomes.
                if page.page_number <= 21 and width == 6:
                    for fields in table:
                        name, catalog, vendor = fields[:3]
                        if name and name != "Name":
                            library.append(
                                [
                                    clean_name(name),
                                    clean_name(catalog),
                                    clean_name(vendor),
                                ]
                            )
                    continue
                culture = "double" if width == 7 else "triple"
                for fields in table:
                    if fields[0] == "Compound":
                        current = None
                        continue
                    if fields[0]:
                        current = clean_name(fields[0])
                    if current is None:
                        raise ValueError("Outcome with no compound label")
                    dose, *markers = [float(str(v).rstrip("%")) for v in fields[2:]]
                    # S3 has no neuronal count (CUX2) column.
                    if culture == "triple":
                        markers.insert(1, None)
                    effects.append([current, culture, dose, *markers])
    members = pd.DataFrame(library, columns=["chemical", "catalog", "vendor"])
    outcomes = pd.DataFrame(
        effects,
        columns=["chemical", "culture", "dose_uM", "map2", "cux2", "synapses", "b3t"],
    )
    if (
        len(members) != 70
        or not members.chemical.is_unique
        or set(outcomes.chemical) - set(members.chemical)
    ):
        raise ValueError("Mismatch to 70-compound source library")
    if outcomes.duplicated(["chemical", "culture", "dose_uM"]).any():
        raise ValueError("Duplicate source condition")
    return members, outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    library, rows = extract(args.source)
    library.to_csv(HERE / "bassil_library.csv", index=False)
    rows.to_csv(HERE / "bassil_readouts.csv", index=False)
