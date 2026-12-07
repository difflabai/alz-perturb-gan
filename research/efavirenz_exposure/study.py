"""Panel-specific training data. Plasma and CSF values are log10 ng/mL."""

import json

import numpy as np
from source import ROOT


def panel_rows(panel):
    return json.loads((ROOT / "points.json").read_text())[panel]


def training(rows, fold):
    train = [r for r in rows if r["fold"] != fold]
    return [r["mark"] for r in train], np.array([[r["x"], r["y"]] for r in train])
