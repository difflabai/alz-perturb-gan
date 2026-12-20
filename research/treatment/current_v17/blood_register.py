"""Register the planned lists before scoring. Refuse drift when attaching outcomes."""

import argparse

import pandas as pd

import blood_bridge as br
import blood_choose as ch
import blood_data as bd
import blood_second as bs
import blood_second_eval as be
import context_data as cd
from v17 import HERE

ROOT = HERE.parents[1] / "rounds"
NAME = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}[bd.STUDY]
TITLES = {
    "all": "all blood tests",
    "near": "two screens at similar amounts",
    "exact": "two screens at the same amount",
}
TAG = {"all": "all", "near": "compare", "exact": "exact"}
LABEL = {
    "ParticleGAN": "ParticleGAN with CellGemma",
    "direct": "Selected genes with CellGemma",
    "projected": "Compressed with CellGemma",
    "complete": "All genes with CellGemma",
    "vehicle": "Control cells with CellGemma",
    "tissue": "Earlier tissue with CellGemma",
    "unsubtracted": "ParticleGAN without blank correction",
    "vehicle_unsubtracted": "Control cells without blank correction",
    "alphabetical": "Alphabetical",
    "uniform": "Equal weights",
    "six": "Six inputs without generation",
    "paired": "ParticleGAN and CellGemma plus LINCS",
    "observed_pair": "Measured and CellGemma plus LINCS",
    "paired_expanded": "ParticleGAN pair with inferred genes",
    "observed_expanded": "Measured pair with inferred genes",
    "single": "Best single score in training",
    "starter": "Best starting weights",
    "elite": "Average of starting finalists",
    "search": "ParticleGAN weight search",
    "forced": "Proposed weights only",
    "random": "Random search",
    "local": "Small changes to finalists",
    "retained_22": "ParticleGAN search, run 1",
    "retained_251": "ParticleGAN search, run 2",
    "forced_22": "Proposals only, run 1",
    "forced_251": "Proposals only, run 2",
}
for p, code in [("landmark", "LINCS"), ("expanded", "LINCS with inferred genes")]:
    for k, t in [
        ("generated", "ParticleGAN"),
        ("direct", "selected"),
        ("projected", "compressed"),
        ("complete", "all"),
    ]:
        LABEL[p + "_" + k] = f"{code}, {t}"


def slug(scope, n):
    if n not in bd.TRAIN:
        raise ValueError("Unknown training study")
    return ROOT / (
        "2026-12-20-blood-" + TAG[scope] + ("-repeat" if n != ch.TRAIN else "")
    )


def register(check=False, outcomes=False):
    _, c, _, raw, _ = ch.frozen()
    orders = be.frozen_sets(raw)
    roster = bs.load("cohort.csv")
    if set(br.GROUPS) != set(LABEL) or len(set(LABEL.values())) != len(LABEL):
        raise ValueError("Incorrect method key")
    ids = (c.drug + " (" + c.inchikey + ")").set_axis(c.inchikey)
    for scope, title_text in TITLES.items():
        keep = roster[roster.eligible if scope == "all" else roster[scope]].inchikey
        for n in bd.TRAIN:
            g = orders[(orders.scope == scope) & (orders.train == n)]
            picks = be.check_scope(g, ch.MAIN if scope == "all" else br.GROUPS, keep)
            title = NAME + " · " + title_text
            source = "BLOOD_PLAN" if scope == "all" else "BLOOD_SECOND_PLAN"
            note = f"Ten choices from {len(keep)} drugs. Retrospective test."
            if len(bd.TRAIN) > 1:
                title += f" · GSE{n}"
                note += " The two training studies use the same three blood donors for testing."
            spec = {
                "title": title,
                "design": note,
                "source": "research/treatment/current_v17/" + source + ".md",
                "endpoint": "A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit.",
            }
            chosen = {LABEL[k]: ids.loc[v].tolist() for k, v in picks.items()}
            path = slug(scope, n)
            if not (check or outcomes):
                path.mkdir(parents=True, exist_ok=True)
            cd.publish(path / "round.json", spec, check or outcomes)
            cd.publish(path / "picks.json", chosen, check or outcomes)
    if outcomes:
        lab = be.universe()[be.bl.MAIN]
        for scope in TITLES:
            keep = roster[roster.eligible if scope == "all" else roster[scope]].inchikey
            score = lab.loc[keep]
            if not score.enough.all():
                raise ValueError("Incomplete assay")
            verdict = pd.DataFrame(
                {
                    "id": ids.loc[keep],
                    "outcome": score.passes.map({True: "pass", False: "fail"}),
                }
            )
            for n in bd.TRAIN:
                cd.publish(slug(scope, n) / "outcomes.csv", verdict, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outcomes", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    register(args.check, args.outcomes)
