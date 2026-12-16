"""Check the measured sources used in the well comparison."""

import hashlib
from pathlib import Path

FILES = [
    "PLAN.md",
    "../exposure_gaps/current.csv",
    "../exposure_gaps/pairs.csv",
    "../exposure_gaps/partial.csv",
    "../exposure_gaps/slots.csv",
    "../repurpose/universe.csv",
    "../repurpose/contrasts.csv.gz",
    "../quality/wells.csv.gz",
    "../extended/concentrations.csv.gz",
    "../extended/signals.csv.gz",
    "../extended/summary.json",
    "../growth_panels/prism.csv",
    "../growth_transfer/families.csv",
    "../growth_transfer/followups.csv",
    "../growth_transfer/additional_checks.csv",
]


def verify(folder):
    expected = "".join(
        hashlib.sha256((folder / p).read_bytes()).hexdigest() + "  " + p + "\n"
        for p in FILES
    )
    if expected != (folder / "SOURCES.sha256").read_text():
        raise ValueError("Changed inputs")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
