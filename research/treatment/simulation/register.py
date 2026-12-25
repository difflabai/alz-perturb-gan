"""Publish the locked shortlists with matching identities in the common leaderboard."""

import argparse
import json
import sys

import levels
import numpy as np
import pandas as pd
import screen as s
from response import ROOT
from simulate import PHASE1, PHASE2, verify

sys.path.insert(0, str(s.BASE.parent))
from score import score

NAME = {"alz": "Alzheimer’s", "copd": "COPD", "osteo": "osteoporosis"}[s.STUDY]
OUTCOME = {
    "alz": "Lower phosphorylated to total tau with preserved ATP in both neuron readings at 5 µM.",
    "copd": "Airway cell growth above the cutoff in both donors at 5 µM. The repeat purchase is a separate check.",
    "osteo": "Membership in the reported follow-up list from a mouse bone formation screen at 10 µM. Unlisted drugs lack individual activity measurements.",
}[s.STUDY]
PREFIX = "2026-12-24-simulation-"


def publish(tag, title, endpoint, design, plan, picks, flags, expected, check):
    path = s.BASE.parent / "rounds" / (PREFIX + tag)
    answer = dict(zip(flags.index.tolist(), flags.tolist(), strict=True))
    if not flags.index.is_unique or not all(type(v) is bool for v in answer.values()):
        raise ValueError("Unresolved endpoints require explicit handling")
    summary = score(picks, answer)
    if {a["method"]: a["hits"] for a in summary} != expected:
        raise ValueError("Score disagrees with the study")
    meta = {
        "design": design,
        "endpoint": endpoint,
        "source": "research/treatment/simulation/" + plan,
        "title": title,
    }
    outcomes = pd.DataFrame(
        {"id": flags.index, "outcome": np.where(flags, "pass", "fail")}
    ).sort_values("id")
    s.save(path / "round.json", meta, check)
    s.save(path / "picks.json", picks, check)
    s.save(path / "outcomes.csv", outcomes, check)


def register(check):
    read = s.read
    for folder in (PHASE1, PHASE2):
        verify(folder)
    assay = read(ROOT / "assay.csv").set_index("key", verify_integrity=True)
    methods = read(ROOT / "methods.csv")
    for scope in s.RUNS:
        panel = assay if scope == "screen" else assay[assay.peak_screen]
        picks, expected = {}, {}
        for folder in (PHASE1, PHASE2):
            locked = json.loads((folder / (scope + "_picks.json")).read_text())
            rows = methods[
                methods.pool.eq(scope) & methods.phase.eq(folder.name)
            ].set_index("method")
            for method, keys in locked.items():
                name = method + " · " + folder.name + " RNA"
                picks[name] = keys
                expected[name] = int(rows.loc[method, "hits"])
        note = (
            " The exposure subset uses an estimated blood peak. Tissue levels remain unknown."
            if scope == "peak"
            else ""
        )
        publish(
            scope,
            f"Did population simulation identify more lab results for {NAME}?"
            + (" Blood peak subset" if scope == "peak" else ""),
            OUTCOME,
            f"Retrospective comparison of {len(panel)} listed medicines. The first lists used predicted RNA. The diagnostic lists used recorded drug RNA.{note}",
            "PLAN.md",
            picks,
            panel.hit,
            expected,
            check,
        )
    for phase in ("high", "low"):
        levels.verify(phase)
    t = read(levels.ROOT / "paired.csv").set_index("inchikey", verify_integrity=True)
    methods = read(levels.ROOT / "methods.csv").set_index("method")
    picks = json.loads((levels.ROOT / "high/picks.json").read_text())
    publish(
        "two-levels",
        f"Did gene activity point the same way at two concentrations for {NAME}?",
        "Agreement of the two drug responses with each other and with the external tissue reference.",
        f"Retrospective. Pick three from {len(t)} medicines using only the higher concentration. The other concentration and growth warnings were checked separately.",
        "LEVEL_PLAN.md",
        picks,
        t.rna_agreement,
        methods.hits.to_dict(),
        check,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    register(ap.parse_args().check)
