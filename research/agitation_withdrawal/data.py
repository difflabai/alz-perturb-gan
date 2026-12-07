"""Five-week initiation trials and their registry safety summaries."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIALS = {"advance1": "NCT03226522", "advance2": "NCT05557409"}
ARMS = ("placebo", "drug")
SYMPTOMS = ("Dizziness", "Somnolence")


def record(path, value, write):
    buf = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(buf)
    elif path.read_text() != buf:
        raise ValueError(f"Stored result differs in {path.name}")


def trial_data(trial):
    raw = (ROOT / "sources" / f"{trial}.json").read_bytes()
    data = json.loads(raw)
    if data["id"] != TRIALS[trial]:
        raise ValueError("Unexpected trial source")
    rows = [
        (data["arms"][arm]["n"], data["arms"][arm]["terms"][symptom])
        for arm in ARMS
        for symptom in SYMPTOMS
    ]
    totals, events = np.array(rows, dtype=int).T
    if len(rows) != 4 or np.any(totals < 2) or np.any((events < 0) | (events > totals)):
        raise ValueError("Invalid safety observations")
    return totals, events, hashlib.sha256(raw).hexdigest()
