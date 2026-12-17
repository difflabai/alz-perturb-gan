"""Compare frozen response directions at equal chemical coverage without outcomes."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUND = ROOT.parent / "rounds/2026-12-17-drug-readouts"
OLD = ROOT.parent / "rounds/2026-12-12-lincs"
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
N, F, A = {
    "copd": (87, 55, [0.5, 5.0]),
    "osteo": (48, 33, [3.0]),
    "alz": (105, 95, [1.0]),
}[STUDY]
MAIN = {"copd": "Smoking groups", "osteo": "Denosumab", "alz": "Disease reversal"}[
    STUDY
]
TRIAL = "Smoking groups"
MIX = "Tissue + CellGemma"
PG = "Tissue + CellGemma + ParticleGAN"
OBS = "Measured first run"
COMPS = ["Three neighbors", "Chemistry", "Coverage"] + ([OBS] if STUDY == "alz" else [])
OLD_METHODS = {
    "structure3": COMPS[0],
    "structure": COMPS[1],
    "metadata": COMPS[2],
    "mean": "Training mean",
    "rna": "RNA",
    "mix": "Chemistry + RNA",
    "plus_empirical": "RNA + measured cells",
    "plus_separate": "RNA + separate models",
    "plus_v17": "RNA + conditional model",
    "observed_minimum": OBS,
}
CG = {
    "chem_text": "CellGemma drug text",
    "chem_reference": "CellGemma control",
    "chem_case": "CellGemma case",
    "chem_observed": "CellGemma measured",
    "chem_separate": "CellGemma generated",
}
SEED = 17122026


def read(f, **kw):
    return pd.read_csv(
        ROOT / f,
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
        low_memory=False,
        **kw,
    )


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(f, t, check=False):
    f = HERE / f
    if isinstance(t, dict):
        b = (
            json.dumps(t, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        ).encode()
    else:
        b = t.to_csv(index=False, lineterminator="\n", float_format="%.15g").encode()
    if f.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if f.read_bytes() != b:
            raise ValueError("Stale " + str(f))
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)


def tissue():
    c = read("repurpose/contrasts.csv.gz").set_index("gene")
    g = read("tissue_check/changes.csv.gz").pivot(
        index="gene", columns="key", values="delta"
    )
    axes = {"Disease reversal": -c.direct, "ParticleGAN reversal": -c.separate}
    if STUDY == "copd":
        sys.path.insert(0, str(ROOT / "tissue_check"))
        from disarm import SMOKE, directions

        d = read("tissue_check/trial_effects.csv.gz").pivot(
            index="gene", columns="group", values="delta"
        )
        b = c.loc[d.index]
        if len(b) != 861 or b.isna().any().any():
            raise ValueError("Changed trial genes")
        _, v, _, _, _ = directions(b)
        axes.update(
            {
                TRIAL: pd.Series(v[SMOKE], index=b.index),
                "Trial genes measured": -b.direct,
                "Trial genes generated": -b.separate,
                "Fluticasone": g.fluticasone_6mo,
                "Budesonide": g.budesonide_6h,
                "Formoterol and budesonide": d["FOR/BUD"],
                "Salmeterol and fluticasone": d["SAL/FLU"],
            }
        )
    elif STUDY == "osteo":
        axes.update(
            {
                MAIN: g.centrifuged,
                "Without SPP1": g.centrifuged.drop("SPP1"),
                "Enriched": g.enriched,
                "Estradiol": g.estradiol,
            }
        )
    else:
        axes.update(
            {
                "Bumetanide": g.bumetanide_vehicle,
                **{
                    f"Sildenafil {level}": g[f"sildenafil_{level}"]
                    for level in [10, 25, 50, 75, 100]
                },
            }
        )
    return pd.DataFrame(axes).sort_index()


def unit(x):
    x = np.asarray(x, float)
    t = x - x.mean(axis=-1, keepdims=True)
    size = np.linalg.norm(t, axis=-1, keepdims=True)
    if not np.isfinite(size).all() or np.any(size < 1e-12):
        raise ValueError("Flat or incomplete response")
    return t / size


def project(x, axes):
    if not x.columns.is_unique or not axes.index.is_unique:
        raise ValueError("Ambiguous landmarks")
    scores = {}
    lengths = {}
    for name, a in axes.items():
        a = a.dropna()
        if len(a) < 800 or not a.index.isin(x.columns).all():
            raise ValueError(f"{name} incomplete")
        scores[name] = unit(x[a.index].to_numpy()) @ unit(a.to_numpy())
        lengths[name] = len(a)
    return pd.DataFrame(scores, index=x.index), lengths


def level_ids(t):
    return (
        t.number.astype(str) + "@" + t.anchor.map(lambda a: f"{a:g}uM")
        if STUDY == "copd"
        else t.id
    )


def inputs():
    p = read("lincs/predictions.csv").query("variant=='main'")
    s = read("cell_state/predictions.csv").query("variant=='main' and key in @p.key")
    h = p[p.rule == "mean"][["key", "family", "name", "number", "id"]].sort_values(
        "key"
    )
    if not (len(h) == N == h.key.nunique() and h.family.nunique() == F):
        raise ValueError("Study population")
    base = h.merge(pd.DataFrame({"anchor": A}), how="cross")
    base["id"] = level_ids(base)
    idx = ["key", "anchor"]
    base = base.set_index(idx)
    x = (
        read("lincs/vectors.csv.gz")
        .query("pool=='full'")
        .set_index(idx)
        .loc[base.index]
        .drop(columns="pool")
    )
    q = (
        read("lincs/summary.csv")
        .query("pool=='full'")
        .set_index(idx)
        .loc[
            base.index,
            ["lines", "signatures", "nearest_factor", "within_two", "exact_um"],
        ]
    )
    if len(x.columns) != 978 or not x.index.is_unique or not base.id.is_unique:
        raise ValueError("Drug levels")
    scores, n = project(x, tissue())
    for t, aliases in [(p, OLD_METHODS), (s, CG)]:
        for key, label in aliases.items():
            if label == OBS and STUDY != "alz":
                continue
            f = t[t.rule == key].set_index("key")
            if (
                len(f) != N
                or not f.index.is_unique
                or set(h.key) != set(f.index)
                or not f.family.sort_index().equals(
                    h.set_index("key").family.sort_index()
                )
            ):
                raise ValueError(f"Changed families in {label}")
            vals = np.column_stack(
                [
                    f.loc[h.key, v]
                    for v in (["z05", "z5"] if STUDY == "copd" else ["score"])
                ]
            )
            np.testing.assert_allclose(vals.max(1), f.loc[h.key, "score"], atol=1e-9)
            scores[label] = vals.ravel()
    ranks = scores.groupby(level="anchor").rank(method="average", pct=True)
    for name, cg in [(MIX, "chem_observed"), (PG, "chem_separate")]:
        scores[name] = 0.5 * (ranks[MAIN] + ranks[CG[cg]])
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing predictions")
    return (
        base.join(q, validate="1:1").reset_index(),
        scores.reset_index(drop=True).round(13),
        n,
    )


def order(t):
    if t.duplicated(["rule", "id"]).any() or t.score.isna().any():
        raise ValueError("Ambiguous slot")
    z = (
        t.sort_values(
            ["rule", "score", "anchor", "key"], ascending=[True, False, True, True]
        )
        .drop_duplicates(["rule", "key"])
        .copy()
    )
    z["rank"] = z.groupby("rule").cumcount() + 1
    if not z.groupby("rule").size().eq(z.key.nunique()).all():
        raise ValueError("Unequal budgets")
    return z.reset_index(drop=True)


def lock(check=False):
    base, signals, n = inputs()
    levels = pd.concat(
        [base.assign(rule=k, score=signals[k]) for k in signals], ignore_index=True
    )
    ranks = order(levels)
    picks = {m: t.id.iloc[:5].tolist() for m, t in ranks.groupby("rule")}
    old = json.loads((OLD / "round.json").read_text())
    emit("levels.csv.gz", levels, check)
    emit("rankings.csv.gz", ranks, check)
    sources = [
        "repurpose/contrasts.csv.gz",
        "tissue_check/changes.csv.gz",
        "lincs/vectors.csv.gz",
        "lincs/summary.csv",
        "lincs/predictions.csv",
        "cell_state/predictions.csv",
    ] + (["tissue_check/trial_effects.csv.gz"] if STUDY == "copd" else [])
    emit(
        "freeze.json",
        {
            "project": STUDY,
            "main": MAIN,
            "compounds": N,
            "families": F,
            "genes": n,
            "sources": {f: hash_file(ROOT / f) for f in sources},
        },
        check,
    )
    emit(ROUND / "picks.json", picks, check)
    emit(
        ROUND / "round.json",
        {
            "title": {
                "copd": "Can lung tissue scores identify airway growth?",
                "osteo": "Can bone tissue scores flag low formation?",
                "alz": "Can neuron RNA identify repeatable cell counts?",
            }[STUDY],
            "endpoint": old["endpoint"],
            "design": f"Retrospective. Same {N} compounds for every method, with five slots each. Historical outcomes. Cell tests only.",
            "source": "research/treatment/drug_readouts/PLAN.md",
        },
        check,
    )
    print(STUDY, N, len(picks), "lists", n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    lock(**vars(parser.parse_args()))
