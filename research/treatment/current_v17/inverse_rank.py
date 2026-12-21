"""Lock a drug list per endpoint before linking measured results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_model as model
    import inverse_tissue as axes
    from calibration_core import HERE, ROOT, D, emit, read, stamp
    from inverse_model import EXPECTED, PLAN, P
require_local(axes, model)
K = 5
FWD = "Forward"
REV = "Reverse"
MIX = "Combined"
CHEM = "Chemistry"
NN = "Three neighbors"
BASE = "Earlier combination"
ENR = "Enrollment"
VAR = {
    "generated": "ParticleGAN",
    "direct": "measured",
    "projected": "projected average",
}
LABELS = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}
LAB = {
    "copd": "Both airway growth Z scores above 1.96 at 5 µM",
    "osteo": "Day 14 upper formation reading no more than 70% of control",
    "alz": "Both tau checks with cell energy preserved at 5 µM",
}
LABDIR = ROOT / "wider_tests"
ROUNDS = {
    "lab": ("lab", LAB[D]),
    "rna": (
        "rna",
        json.loads(
            (ROOT.parent / "rounds/2026-12-21-calibration/round.json").read_text()
        )["endpoint"],
    ),
}
if D != "osteo":
    ROUNDS["daily"] = (
        "daily",
        json.loads(
            (
                ROOT.parent / "rounds/2026-12-20-everyday-structure/round.json"
            ).read_text()
        )["endpoint"],
    )
ROUND = ROOT.parent / "rounds"
OUTS = [
    "choices.csv.gz",
    "scores.csv.gz",
    "identities.csv",
    "matches.csv",
    "inputs.json",
]
FILES = [
    HERE / f
    for f in (
        "inverse_model.py",
        "inverse_tissue.py",
        "inverse_rank.py",
        "INVERSE_PLAN.md",
        "calibration_core.py",
        "context_data.py",
        "context/profiles.json",
        "context/differences.csv.gz",
        "context/lock.json",
        "context/rankings.csv.gz",
        "calibration/orders.csv.gz",
        "calibration/roster.csv",
        "calibration/assay.csv",
        "calibration/lock.json",
        "everyday/panel.csv",
        "everyday/ranks.csv",
        "everyday/lock.json",
    )
]
FILES += [
    ROOT / "repurpose/universe.csv",
    LABDIR / "compounds.csv",
    LABDIR / "identity.csv",
]
FILES += [
    HERE / s
    for s in {
        "copd": ["controls/profiles.csv.gz"],
        "osteo": [
            "blood/axes.csv.gz",
            "formation/lock.json",
            "formation/profiles.npz",
            "formation/profile_map.csv.gz",
        ],
        "alz": ["predicted/genes.csv.gz"],
    }[D]
]
LOCK = P / "lock.json"


def path(panel):
    return ROUND / f"2026-12-21-inverse-{panel}"


def checked(s, fn, field=None):
    manifest = json.loads((HERE / s).read_text())
    if field is not None:
        manifest = manifest[field]
    f = HERE / fn
    if stamp(f) != manifest[str(f.relative_to(ROOT.parent))]:
        raise ValueError("Changed previous ranking")
    return read(f)


def tables():
    previous = checked("context/lock.json", "context/rankings.csv.gz", "digests")
    drugs = read(LABDIR / "compounds.csv").query("test").copy()
    raw = previous[
        previous.pool.eq("no RNA required")
        & previous.fraction.eq(1)
        & previous.rule.eq(CHEM)
    ]
    pd.testing.assert_frame_equal(
        drugs.set_index("key")[["name", "family", "previous"]].sort_index(),
        raw.set_index("key")[["name", "family", "previous"]].sort_index(),
    )
    wide = raw[["key", "name", "family", "id"]].copy()
    wide["block"] = "lab"
    wide["near"] = wide.key.isin(previous.loc[previous.pool.eq("near"), "key"])
    info = (
        read(LABDIR / "identity.csv")
        .query("test")
        .set_index("key", verify_integrity=True)
    )
    wide["strict"] = info.loc[wide.key].strict.to_numpy()
    orders = checked("calibration/lock.json", "calibration/orders.csv.gz", "files")
    rna = checked("calibration/lock.json", "calibration/roster.csv", "files")
    patient = checked("everyday/lock.json", "everyday/ranks.csv").query(
        "panel=='structure'"
    )
    daily = read(HERE / "everyday/panel.csv").rename(
        columns={"key": "id", "inchikey": "key"}
    )
    hist = read(ROOT / "repurpose/universe.csv").rename(
        columns={"key": "id", "inchikey": "key"}
    )
    daily["block"] = "daily"
    daily["family"] = daily.key.str[:14]
    hist["block"] = "history"
    return wide, previous, rna, orders, daily, patient, hist


def block_data(keys):
    w, lab, rna, assay, p, trials, h = tables()
    sets = []
    for tag, panel in [("lab", w), ("rna", rna), ("daily", p), ("library", h)]:
        eligible = panel.role.isin(["listed", "history"]) if tag == "library" else True
        g = panel[["id", "name", "block", "key", "family"]].copy()
        g["panel"] = tag
        g["matched"] = panel.key.isin(keys)
        g["eligible"] = eligible
        sets.append(g)
    audit = pd.concat(sets, ignore_index=True)
    w, rna, p, h = [g[g.key.isin(keys)].copy() for g in (w, rna, p, h)]
    h = h[h.role.isin(["listed", "history"])].copy()
    if (len(w), int(w.near.sum()), len(rna), len(p), len(h)) != EXPECTED[D]:
        raise ValueError("Changed drug coverage")
    return w, lab, rna.drop_duplicates("id"), assay, p, trials, h, audit


def disease_scores(net, views, keys):
    values = {}
    kinds = list(keys)
    for state, z in views:
        # Contrasts are reference to disease or maturation. Reverse this direction.
        x = z.to_numpy(float).T
        result = net.predict(
            np.vstack([-x, x, np.zeros_like(x[:1])]), z.index, kinds, state
        )
        t = pd.DataFrame(
            result.T,
            index=pd.Index(kinds, name="key"),
            columns=[*axes.MODES, *["opposite_" + k for k in axes.MODES], "blank"],
        )
        values[state] = t
    return values


def pair(a, b):
    if not a.index.equals(b.index):
        raise ValueError("Different ranking universes")
    return (a.rank(pct=True) + b.rank(pct=True)) / 2


def selected(z, scores, test, k, frac=1.0):
    if len(z) < k or not z.id.is_unique or not z.index.is_unique or not k:
        raise ValueError("Bad selection size or identity")
    part = []
    for label, v in scores.items():
        if not v.index.equals(z.index) or not np.isfinite(v).all():
            raise ValueError("Mismatched inputs " + label)
        t = z[["id", "block", "name", "key", "family"]].copy()
        t["score"] = v
        t["panel"] = test
        t["fraction"] = frac
        t["method"] = label
        t = t.sort_values(
            ["score", "id" if test == "rna" else "key"], ascending=[False, True]
        )
        t["rank"] = np.arange(1, len(t) + 1)
        t["chosen"] = t["rank"] <= k
        t["tied"] = v.eq(t.score.iloc[k - 1]).sum()
        part.append(t)
    return pd.concat(part, ignore_index=True)


def label(k, method):
    return method if k == "generated" else method + " · " + VAR[k]


def score_block(t, old, outputs, panel):
    z = t.set_index("id", drop=False)
    z.index.name = None

    def take(u):
        v = u.loc[z.key].copy()
        v.index = z.index
        return v

    state = "assay" if panel == "rna" else axes.MAIN
    back = take(outputs[state])

    def get(rule):
        r = old.loc[old.method.eq(rule)].set_index("id", verify_integrity=True)
        q = r.loc[z.index]
        if not np.array_equal(z.key, q.key):
            raise ValueError("Wrong material")
        return q.score

    v = {}
    for k, top in VAR.items():
        m = {
            "rna": "Chemistry + "
            + {
                "measured": "Measured",
                "ParticleGAN": "ParticleGAN",
                "projected average": "Compressed",
            }[top],
            "daily": "gene_" + k,
        }.get(panel, "New CellGemma · " + top)
        f = get(m)
        v[label(k, FWD)] = f
        v[label(k, REV)] = back[k]
        v[label(k, MIX)] = pair(f, back[k])
    v["Opposite"] = back.opposite_generated
    v["Difference"] = back.generated - back.opposite_generated
    v["Blank"] = back.blank
    if panel != "rna":
        v["Unscaled"] = take(outputs[axes.MAIN + "_plain"]).generated
        v["Combined unscaled"] = pair(v[FWD], v["Unscaled"])
        if D == "osteo":
            v["Breakdown"] = take(outputs["tissue"]).generated
            v["Combined breakdown"] = pair(v[FWD], v["Breakdown"])
    if panel == "daily":
        v[ENR] = get("enrolled")
    else:
        v[CHEM] = get(CHEM)
        v[NN] = get(NN)
        if panel == "near":
            v[BASE] = get("Tissue + New CellGemma · ParticleGAN")
    return z, v


def combine(views, groups):
    w, lab, rna, assay, p, trials, h, _ = groups
    out = []
    for frac in [0.25, 0.5, 1.0]:
        for panel in ["lab", "near"]:
            a = lab[
                lab.pool.eq("no RNA required" if panel == "lab" else "near")
                & lab.fraction.eq(frac)
            ].rename(columns={"rule": "method"})
            x = w if panel == "lab" else w[w.near]
            z, v = score_block(x, a, views, panel)
            out.append(selected(z, v, panel, K, frac))
        for block, t in rna.groupby("block"):
            y = assay[assay.block.eq(block) & assay.fraction.eq(frac)]
            z, v = score_block(t, y, views, "rna")
            out.append(selected(z, v, "rna", K, frac))
    if len(p) >= 2:
        a = trials.rename(columns={"parent": "id"}).copy()
        a["key"] = a.id.map(p.set_index("id").key)
        z, v = score_block(p, a, views, "daily")
        out.append(selected(z, v, "daily", min(len(p) // 2, 4)))
    index = h.set_index("key", drop=False)
    index.index.name = None
    back = views[axes.MAIN].loc[index.index]
    v = {label(k, REV): back[k] for k in axes.MODES}
    v["Opposite"] = back.opposite_generated
    v["Blank"] = back.blank
    out.append(selected(index, v, "library", K))
    return pd.concat(out, ignore_index=True)


def picks(z, panel):
    r = z[z.panel.eq(panel) & z.fraction.eq(1) & z.chosen].sort_values(
        ["method", "block", "rank"]
    )
    n = r.groupby("method").size()
    if (
        n.nunique() != 1
        or (panel != "daily" and n.iloc[0] != (10 if panel == "rna" else K))
        or r.duplicated(["method", "id"]).any()
    ):
        raise ValueError("Unequal or duplicated picks")
    return r.groupby("method").id.agg(list).to_dict()


def receipt():
    fs = [
        *FILES,
        *[P / name for name in OUTS],
        *[path(t) / key for t in ROUNDS for key in ("round.json", "picks.json")],
    ]
    return {
        "plan": PLAN,
        "catalogue": stamp(model.CATALOGUE),
        "weights": list(model.HASHES),
        "digests": {str(f.relative_to(ROOT.parent)): stamp(f) for f in fs},
    }


def frozen():
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Drug ranking changed")
    t = read(P / "choices.csv.gz")
    for tag in ROUNDS:
        if json.loads((path(tag) / "picks.json").read_bytes()) != picks(t, tag):
            raise ValueError("Changed choices")
    return t


def run(net, source, cache, check):
    g = block_data(net.groups.index)
    m = g[-1]
    keys = sorted(m.loc[m.matched & m.eligible, "key"].unique())
    query = disease_scores(net, axes.all_views(source, cache), keys)
    choices = combine(query, g)
    rows = pd.concat(
        [t.reset_index().assign(state=k) for k, t in query.items()], ignore_index=True
    )
    emit(P / OUTS[0], choices, check)
    emit(P / OUTS[1], rows, check)
    emit(P / OUTS[2], net.meta[net.meta.key.isin(keys)], check)
    emit(P / OUTS[3], m, check)
    emit(P / OUTS[4], net.audit, check)
    for tag, (name, endpoint) in ROUNDS.items():
        spec = {
            "title": LABELS[D] + " · reverse drug search · " + name,
            "endpoint": endpoint,
            "source": "research/treatment/current_v17/INVERSE_PLAN.md",
            "design": "Retrospective. Same compounds and slots for each ranking, frozen before grading.",
        }
        emit(path(tag) / "round.json", spec, check)
        emit(path(tag) / "picks.json", picks(choices, tag), check)
    emit(LOCK, receipt(), check)
    frozen()
    print(
        "Frozen", D, len(keys), "parents", len(choices), "ranks", len(ROUNDS), "rounds"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("weights", "source", "cache"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(model.Retrieval(args.weights), args.source, args.cache, args.check)
