"""Register trial lists before fetching clinical outcomes."""

import argparse
import json

import numpy as np
import pandas as pd

import everyday_infer as f
import everyday_screen as es
from context_data import publish
from everyday_screen import HERE, OUT, D, read, save, stamp

ROUNDS = {"target": "Target", "structure": "Molecule"}
BUDGET = 2 if D == "osteo" else 4
PG = "generated"
GEMMA = "gene_generated"
MAIN = {"target": PG, "structure": GEMMA}
BASE = {
    PG: "ParticleGAN target",
    "direct": "Measured target",
    "projected": "Compressed target",
    "abundance": "Reference target activity",
    "other": "Other indications",
    "popularity": "Number of drugs",
    "enrolled": "Study size",
    "alphabetical": "Alphabetical",
}
NAMES = {
    PG: "ParticleGAN",
    "direct": "measured",
    "projected": "compressed",
    "complete": "complete",
}
TRAIN = tuple(f.bf.ba.bd.TRAIN)
STUDY = {
    "copd": "COPD breathing questionnaire",
    "osteo": "New fractures",
    "alz": "Daily abilities",
}[D]
SIMPLE = {k for k in BASE if k != PG}


def manifest(panel):
    return HERE.parents[1] / "rounds" / ("2026-12-20-everyday-" + panel)


def cosine(v, w, center=False):
    if center:
        v = v - v.mean(axis=1, keepdims=True)
        w = w - w.mean()
    norm = np.linalg.norm(v, axis=1) * np.linalg.norm(w)
    if not np.isfinite(norm).all() or norm.min() < 1.0e-14:
        raise ValueError("Undefined comparison")
    return -(v @ w) / norm


def molecules(raw, panel, tissue, blood, values):
    x = (
        raw[raw.molecule]
        .set_index("parent", verify_integrity=True)
        .loc[panel.key]
        .copy()
    )
    x.index.name = "parent"
    z = {k: v[1:] - v[0] for k, v in values.items()}
    if not set(z) == set(f.KEYS) or any(len(t) != len(x) for t in z.values()):
        raise ValueError("Wrong prompt roster")
    titles = BASE.copy()
    for tag, n in NAMES.items():
        if tag != "complete":
            for prefix, name, mat in [
                ("gene", "tissue", z[tag]),
                ("delta", "tissue difference", z[tag] - z["reference"]),
            ]:
                k = prefix + "_" + tag
                x[k] = cosine(mat, tissue[tag].to_numpy())
                titles[k] = "CellGemma " + name + " · " + n
        for study in TRAIN:
            k = f"blood_{study}_{tag}"
            signal = z[f"{study}_{tag}"]
            x[k] = cosine(signal, blood[f"{study}_full_{tag}"].to_numpy(), True)
            titles[k] = f"CellGemma blood {study} · " + n
        if tag != "complete":
            k = "cross_" + tag
            cols = ["gene_" + tag, f"blood_{TRAIN[0]}_{tag}"]
            x[k] = x[cols].rank(pct=True, method="average").mean(axis=1)
            titles[k] = "CellGemma tissue and blood · " + n
    return x.reset_index(), titles


def ranking(t, key):
    if not np.isfinite(t[key].to_numpy()).all() or not t.parent.is_unique or not len(t):
        raise ValueError("Unrankable")
    return t.sort_values([key, "parent"], ascending=[False, True]).parent.to_list()


def prepare():
    values = f.frozen()
    panel, tissue, blood = f.tables()
    raw = read(OUT / "targets.csv")
    small, labels = molecules(raw, panel, tissue, blood, values)
    return {"target": (raw[raw.mapped].copy(), BASE), "structure": (small, labels)}


def receipt():
    files = [
        OUT / k
        for k in [
            "source.json",
            "forecast.json",
            "scores.csv",
            "ranks.csv",
            "methods.csv",
        ]
    ]
    files += [HERE / "everyday_rank.py"]
    files += [manifest(p) / s for p in ROUNDS for s in ("round.json", "picks.json")]
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in files}


def frozen():
    es.frozen()
    if json.loads((OUT / "lock.json").read_bytes()) != receipt():
        raise ValueError("Ranking changed")
    return read(OUT / "ranks.csv")


def run(check=False):
    groups = prepare()
    scores = groups["structure"][0]
    save("scores.csv", scores, check)
    rows = []
    all_methods = []
    for p, (t, labels) in groups.items():
        n = min(len(t) // 2, BUDGET)
        if n == 0 or len(labels) != len(set(labels.values())):
            raise ValueError("Bad method")
        folder = manifest(p)
        picks = {}
        for col, title in labels.items():
            order = ranking(t, col)
            picks[title] = order[:n]
            nums = t.set_index("parent")[col]
            counts = t.set_index("parent").loc[order, ["trial", "drug"]].reset_index()
            counts["panel"] = p
            counts["method"] = col
            counts["rank"] = np.arange(len(order)) + 1
            counts["score"] = nums.loc[order].values
            counts["picked"] = counts["rank"] <= n
            rows.append(counts)
            baseline = col in SIMPLE or (p == "structure" and col in BASE)
            if "generated" not in col:
                baseline = True
            all_methods.append(
                {
                    "panel": p,
                    "method": col,
                    "name": title,
                    "k": n,
                    "primary": col == MAIN[p],
                    "baseline": baseline,
                }
            )
        publish(folder / "picks.json", picks, check)
        publish(
            folder / "round.json",
            {
                "title": STUDY + " · " + ROUNDS[p].lower() + " ranking",
                "source": "research/treatment/current_v17/EVERYDAY_PLAN.md",
                "design": "Retrospective. One selected placebo comparison per parent. Includes previously reviewed trials and secondary measures.",
                "endpoint": "Nominal superiority in "
                + STUDY.lower()
                + ". A test of ranking only. Larger effects, harms and replication are separate.",
            },
            check,
        )
        print(D, p, len(t), n, len(labels), picks[labels[MAIN[p]]], flush=True)
    save("ranks.csv", pd.concat(rows, ignore_index=True), check)
    save("methods.csv", pd.DataFrame(all_methods), check)
    save("lock.json", receipt(), check)
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
