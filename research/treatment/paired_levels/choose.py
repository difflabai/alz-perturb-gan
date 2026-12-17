"""Select pairs using counts, concentrations and identity without reading the target."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "matched_cells"
sys.path.insert(0, str(PREVIOUS))
import fixed
import pairs
from fixed import ROOT, STUDY, frame, stamp

ROUND = ROOT.parent / "rounds/2026-12-17-paired-levels"
PRIMARY = "in range"
WIDER = "without cap"
TRAIN = "development"


def emit(name, tab, check=False):
    fixed.emit(HERE / name, tab, check)


def roster(check=False):
    q = frame(PREVIOUS / "cohort.csv")
    target, sources, _ = pairs.levels()
    tables = []
    for g in q.itertuples():
        eligible = g.fold < 0
        old = g.status == "entered"
        if not eligible and not old:
            continue
        row = {
            "key": g.key,
            "name": g.name,
            "family": g.family,
            "previous": old,
            "fold": int(max(g.fold, -1)),
            "lab": g.lab,
            "free_peak": g.free_peak,
            "planned": g.planned,
            "changes_list": g.changes_list,
        }
        compare = (
            [(WIDER, fixed.LIMIT), (PRIMARY, g.free_peak)]
            if eligible
            else [(TRAIN, fixed.LIMIT)]
        )
        for panel, limit in compare:
            candidate = pairs.lock(pairs.choices(sources[g.key], limit, target[g.key]))
            if panel == PRIMARY:
                if (candidate["lines"] > 0) != (g.target_also >= 3):
                    raise ValueError("Unexpected cap coverage")
            elif candidate["lines"] != g.lines or not np.allclose(
                [candidate["low"], candidate["high"]],
                [g.low, g.high],
                rtol=0,
                atol=0,
                equal_nan=True,
            ):
                raise ValueError("Pair mismatch")
            tables.append(dict(panel=panel, **row, **candidate))
    z = pd.DataFrame(tables).sort_values(["panel", "key"], ignore_index=True)
    if (
        z.duplicated(["panel", "key"]).any()
        or (z.groupby("family").fold.nunique() > 1).any()
    ):
        raise ValueError("Family overlap")
    if z[z.panel == PRIMARY].key.nunique() != len(q[q.fold.lt(0)]):
        raise ValueError("Incomplete accounting")
    if ((z.panel == PRIMARY) & z.high.gt(z.free_peak)).any():
        raise ValueError("Peak exceeded")
    emit("coverage.csv", z, check)
    print(STUDY, z[z.lines > 0].groupby(["panel", "previous"]).size().to_dict())


def selection(cache, check=False):
    import project_source as project

    schedule = frame(HERE / "coverage.csv")
    for tag, panels in [("all", [WIDER, TRAIN]), ("cap", [PRIMARY])]:
        book = schedule[schedule.panel.isin(panels) & schedule.lines.gt(0)].copy()
        if not book.key.is_unique:
            raise ValueError("Each panel uses a different list")
        book["status"] = "entered"
        # Suppress the prior optional questions, leaving only the selected pair.
        book["blood_lines"] = 0
        book["nearby"] = 0
        original = project.frame

        def here(f, *args, book=book, original=original, **kwargs):
            if f == PREVIOUS / "cohort.csv":
                return book.copy()
            return original(f, *args, **kwargs)

        def save(f, t, verify, tag=tag):
            emit(tag + "_" + f, t, verify)

        with patch.multiple(project, frame=here, emit=save):
            project.prepare(cache, check)


def sources(check=False):
    # Keep the original inputs frozen even when a wider study joins the archive.
    files = [
        "matched_cells/" + f
        for f in [
            "pairs.py",
            "fixed.py",
            "features.py",
            "fit.py",
            "project_source.py",
            "cohort.csv",
            "plates.csv.gz",
            "growth_audit.py",
            "features.csv",
            "outcomes.csv",
            "predictions.csv.gz",
        ]
    ]
    files += [
        "repurpose/contrasts.csv.gz",
        "repurpose/release.py",
        "individual_wells/cutoffs.csv",
        "individual_wells/levels.csv.gz",
        "wider_plates/levels.csv.gz",
        "parent_levels/current.csv",
        "formulation.source.json",
    ]
    emit("inputs.json", {f: stamp(ROOT / f) for f in files}, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    sources(a.check)
    roster(a.check)
    if a.cache:
        selection(a.cache, a.check)
