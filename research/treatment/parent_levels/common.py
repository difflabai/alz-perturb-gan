"""Re-use the published measurement rule and per-plate audit with a new input table."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREATMENT = HERE.parent
sys.path.insert(0, str(TREATMENT / "plasma_review"))
import cohort as old
import evaluate
from cohort import lab, states, windows

__all__ = [
    "HERE",
    "TREATMENT",
    "before",
    "evaluate",
    "lab",
    "load",
    "old",
    "save",
    "states",
    "windows",
]


def load(name):
    return lab.read(HERE / name)


def save(name, rows, check, fields=None):
    lab.emit(str(HERE / name), rows, check, fields)


def before():
    return lab.index(old.read("current.csv"))
