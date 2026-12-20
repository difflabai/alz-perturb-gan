"""Family-held-out drug rankings with a single context change at a time."""

import argparse
import importlib
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import context_data as cd
import context_forward as cf
from context_data import OUT, PAIRS, ROOT, WIDE, D, publish, read, stamp


def study_modules():
    # The donor and drug studies both have inputs.py and fit.py. Only expose
    # the earlier drug routines while resolving their local imports.
    with (
        patch.dict(sys.modules),
        patch.object(sys, "path", [str(WIDE), str(ROOT / "drug_readouts"), *sys.path]),
    ):
        for key in ("inputs", "fit", "predict", "evaluate"):
            sys.modules.pop(key, None)
        modules = [
            importlib.import_module(key)
            for key in ("roster", "inputs", "fit", "predict", "vectors", "evaluate")
        ]
        for m in modules:
            if m.__name__ != "predict" and WIDE / (m.__name__ + ".py") != cd.Path(
                m.__file__
            ):
                raise ValueError("Wrong study module")
        return modules


roster, inputs, fit, predict, vectors, evaluate = study_modules()
unit = predict.unit
unpack = vectors.unpack

META = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}[D]
ENDPOINT = {
    "copd": "Higher growth in both airway donors at 5 µM",
    "osteo": "Warning for low formation marker on day 14",
    "alz": "Both tau changes with preserved cell energy at 5 µM",
}[D]
ROUND = ROOT.parent / "rounds" / "2026-12-19-cell-context"
TAGS = {
    "direct": "measured",
    "projected": "projected average",
    "generated": "ParticleGAN",
}
GEM = {k: "New CellGemma · " + v for k, v in TAGS.items()}
COMBO = {k: "Tissue + " + v for k, v in GEM.items()}
TARGET = {k: "New tissue · " + v for k, v in TAGS.items()}
REVERSE = {k: "Reversal + " + v for k, v in GEM.items()}
MAIN = COMBO[cd.MODEL]
COMPS = [*inputs.COMPS, inputs.PRIME, COMBO[cd.DIRECT], COMBO[cd.PROJ]]
NEAR = "near"
OPEN = "no RNA required"
COUNTS = {"copd": (691, 588), "osteo": (79, 37), "alz": (1516, 1086)}
N = 5


def drug_vectors(t, bits, v):
    values = {}
    for state in cd.CONTEXTS:
        part = t[t.state.eq(state)]
        if part.key.tolist() != ["blank", *v.key]:
            raise ValueError("Drug list changed")
        z = unpack(bits[part.index, 1]).astype(float)
        values[state] = z[1:] - z[0]
    return {s: values[s] - values[cd.BASE] for s in PAIRS}


def similarity(a, b):
    if not a.shape == b.shape or a.ndim != 2:
        raise ValueError("Mismatched drug vectors")
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if (den <= 0).any() or not np.isfinite(den).all():
        raise ValueError("Invalid response")
    return (a * b).sum(axis=1) / den


def similarity_table(v, rep):
    t = v[["key", "test", "family"]].copy()
    for k in PAIRS:
        t[k + "_length"] = np.linalg.norm(rep[k], axis=1)
        for r in PAIRS:
            if k < r:
                t[k + "_" + r] = similarity(rep[k], rep[r])
    return t


def reversal():
    t = read(OUT / "differences.csv.gz").set_index("gene")
    z = read(WIDE / "vectors.csv.gz")
    q = z[z.pool.eq(NEAR)].drop(columns="pool").set_index("key", verify_integrity=True)
    genes = q.columns.intersection(t.index)
    if len(genes) < 600 or len(genes) != len(set(genes)):
        raise ValueError("Incomplete landmark panel")
    reversed_changes = (
        unit(q[genes].to_numpy()) @ unit(-t.loc[genes, list(PAIRS)].to_numpy().T).T
    )
    x = pd.DataFrame(
        reversed_changes, columns=[TARGET[k] for k in PAIRS], index=q.index
    )
    return x, len(genes)


def combine(cells, main, axes):
    panel = cells.copy()
    for k in PAIRS:
        r = panel[GEM[k]].rank(pct=True)
        panel[COMBO[k]] = (0.5 * (r + main.rank(pct=True))).round(13)
        panel[TARGET[k]] = axes[TARGET[k]]
        panel[REVERSE[k]] = (0.5 * (r + axes[TARGET[k]].rank(pct=True))).round(13)
    return panel


def earlier(v, scores, pool, fraction):
    prior = scores[scores.pool.eq(pool) & scores.fraction.eq(fraction)].copy()
    if prior.empty:
        raise ValueError("Missing earlier predictions")
    h = v.set_index("key").loc[prior.key]
    for key in ["family", "name", "previous"]:
        if not np.array_equal(h[key], prior[key]):
            raise ValueError("Drug identity changed")
    return prior


def fit_views(v, chem, order, y, rep, old, strict):
    allow = np.ones(len(v), bool)
    if strict:
        audit = read(WIDE / "identity.csv")
        if not audit.key.equals(v.key) or audit.strict.dtype != bool:
            raise ValueError("Changed identity audit")
        allow = audit.strict.to_numpy()
    train = allow & fit.eligible(v)
    query = np.flatnonzero(allow & v.test.to_numpy())
    matrices = {GEM[k]: (chem + roster.kernels.cosine(rep[k])) / 2 for k in PAIRS}
    results, audit = fit.predict(v, y, chem, matrices, train, query, order, False)
    scores = read(WIDE / "signals.csv")
    tissue = scores[scores.pool.eq(NEAR)].set_index("key", verify_integrity=True)[
        inputs.MAIN
    ]
    rev, coverage = reversal()
    if set(tissue.index) != set(rev.index):
        raise ValueError("Unmatched signs")
    out = []
    for frac, z in results.items():
        keep = z.index[z.index.isin(tissue.index)]
        joined = combine(z.loc[keep], tissue.loc[keep], rev.loc[keep])
        if not strict and (len(z), len(keep)) != COUNTS[D]:
            raise ValueError("Different pool")
        for pool, new in zip(
            ["strict", "strict near"] if strict else [OPEN, NEAR],
            [z, joined],
            strict=True,
        ):
            previous = earlier(v, old, pool, frac)
            fresh = fit.ranked(v, new, pool, frac)
            for _, a in previous.groupby("rule"):
                if not (len(a) == len(new) and set(a.key) == set(new.index)):
                    raise ValueError("Unpaired comparison")
            if set(previous.rule) & set(fresh.rule):
                raise ValueError("Reused name")
            out += [fresh, previous]
    return pd.concat(out, ignore_index=True), pd.DataFrame(audit).assign(
        strict=strict, landmarks=coverage
    )


def primary(t, pool=NEAR):
    subset = t[t.pool.eq(pool) & t.fraction.eq(1)].copy()
    if (
        subset.empty
        or subset.duplicated(["rule", "key"]).any()
        or not np.isfinite(subset.score).all()
    ):
        raise ValueError("Bad panel")
    expected = COUNTS[D][int(pool == NEAR)]
    for _, a in subset.groupby("rule"):
        z = a.sort_values(["score", "key"], ascending=[False, True])
        if len(z) != expected or not np.array_equal(
            z["rank"], np.arange(1, len(z) + 1)
        ):
            raise ValueError("Inconsistent ranks")
    if pool == NEAR and not {MAIN, *COMPS}.issubset(subset.rule):
        raise ValueError("Missing control")
    return subset


def selections(t):
    q = primary(t)
    return {
        rule: a.sort_values("rank").head(N).id.to_list()
        for rule, a in q.groupby("rule")
    }


def lock():
    files = [
        OUT / p
        for p in (
            "profiles.json",
            "inference.json",
            "features.csv.gz",
            "training.csv",
            "rankings.csv.gz",
        )
    ]
    files.extend(
        [
            cd.HERE / "context_rank.py",
            ROUND / "picks.json",
            ROUND / "round.json",
            *[WIDE / p for p in ("inputs.py", "fit.py", "roster.py", "vectors.py")],
        ]
    )
    return {
        "study": D,
        "protocol": cd.PLANS[D],
        "code_kernel": stamp(cf.CODE / "morphology/kernels.py"),
        "digests": {str(f.relative_to(ROOT.parent)): stamp(f) for f in files},
    }


def frozen():
    cf.frozen()
    if json.loads((OUT / "lock.json").read_text()) != lock():
        raise ValueError("Unverified forecasts")
    t = read(OUT / "rankings.csv.gz")
    if selections(t) != json.loads((ROUND / "picks.json").read_text()):
        raise ValueError("Changed order")
    primary(t, OPEN)
    return t


def run(check):
    inputs.check_sources()
    t, bits = cf.frozen()
    v, chem, order = inputs.study()
    y = fit.training(v)
    rep = drug_vectors(t, bits, v)
    publish("features.csv.gz", similarity_table(v, rep), check)
    raw = read(WIDE / "predictions.csv.gz")
    a, b = zip(
        *(fit_views(v, chem, order, y, rep, raw, s) for s in [False, True]), strict=True
    )
    data = pd.concat(a, ignore_index=True)
    publish("rankings.csv.gz", data, check)
    publish("training.csv", pd.concat(b, ignore_index=True), check)
    info = {
        "title": META + " · changing what CellGemma sees",
        "endpoint": ENDPOINT + ".",
        "design": "A replay on the original compounds, holding out related drugs. This compares laboratory rankings only.",
        "source": "research/treatment/current_v17/CONTEXT_PLAN.md",
    }
    publish(ROUND / "round.json", info, check)
    publish(ROUND / "picks.json", selections(data), check)
    publish("lock.json", lock(), check)
    frozen()
    print(
        D,
        len(data),
        "predictions",
        len(selections(data)),
        "rules in the main comparison",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
