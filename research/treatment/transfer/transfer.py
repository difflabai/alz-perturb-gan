"""Lock the cross-network retrieval rule against human outcomes."""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from chemical import features
from cohort import ANCHORS, PROJECTS, chemistry, folder, held, therapy
from forward import audit, unpack

# isort: off
from resources import NAMES, read, save
from trial_rank import LABELS, SLOTS
# isort: on

ROUND = "2026-12-12-pretrained"
PRIMARY = "fusion"
PAIRS = {
    PRIMARY: "ParticleGAN with CellGemma, ChemBERTa and tau network",
    "measured_mix": "Measured state with the same networks",
    "joint_mix": "Joint ParticleGAN with the same networks",
    "reference_mix": "Reference state with the same networks",
    "prefix_mix": "Before cell profile with the same networks",
    "chem_only": "ChemBERTa and tau network",
    "omit_tau": "Separate state with ChemBERTa only",
    "omit_bert": "Separate state with tau network only",
    "fingerprint": "Morgan similarity",
    "action": "Same target and action",
    "target": "Shared mechanism target",
    "chemberta": "ChemBERTa",
    "assay": "Tau and viability network",
    "cg_separate": "CellGemma on separate ParticleGAN",
    "cg_conditional": "CellGemma on joint ParticleGAN",
    "cg_direct": "CellGemma on measured state",
    "cg_reference": "CellGemma on reference state",
    "prefix": "CellGemma before cell profile",
}
METHODS = {
    **PAIRS,
    **{
        k: LABELS[k]
        for k in [
            "cell_separate",
            "cell_direct",
            "separate",
            "direct",
            "other",
            "enrolled",
        ]
    },
}


def round_dir(d):
    return folder(d).parents[1] / "rounds" / ROUND


@lru_cache(maxsize=1)
def links():
    m = read(
        "drug_mechanism_of_action", ["actionType", "chemblIds", "targets", "targetName"]
    ).explode("chemblIds")
    m["key"] = m.chemblIds.map(chemistry().parent)
    t = m.explode("targets").dropna(subset=["key", "targets"])
    t = t[["key", "targets", "targetName", "actionType"]].fillna("").drop_duplicates()
    return t.sort_values(list(t.columns)).reset_index(drop=True)


def mechanism(keys):
    families, actions = {}, {}
    for r in links().itertuples():
        families.setdefault(r.key, set()).add(r.targets)
        if r.actionType and r.actionType != "UNKNOWN":
            actions.setdefault(r.key, set()).add((r.targets, r.actionType))
    return [[kind.get(k, set()) for k in keys] for kind in [families, actions]]


def cosine_to(x, idx):
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Bad embedding")
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not (lengths > 0).all():
        raise ValueError("Zero vector")
    z = x / lengths
    return z @ z[idx].T


def tanimoto(x, idx):
    u = x.astype(float)
    both = u @ u[idx].T
    size = u.sum(axis=1)
    total = size[:, None] + size[None, idx] - both
    if (total <= 0).any():
        raise ValueError("Empty union")
    return both / total


def pairwise(panel, data, vectors):
    """Every score uses the same two references, one at a time."""
    ids = panel.key.to_numpy()
    ix = np.flatnonzero(panel.anchor)
    if len(ix) != 2 or not panel.key.is_unique:
        raise ValueError("References")
    targets, actions = mechanism(ids)
    base = {
        "fingerprint": tanimoto(data["fingerprint"], ix),
        "chemberta": cosine_to(data["chemberta"], ix),
        "assay": np.mean([cosine_to(x, ix) for x in data["assay"]], axis=0),
    }
    for key, sets in [("target", targets), ("action", actions)]:
        base[key] = np.array([[int(bool(g & sets[j])) for j in ix] for g in sets])
    for key, x in vectors.items():
        base[key] = cosine_to(x, ix)
    return {key: x[~panel.anchor] for key, x in base.items()}


def blend(base):
    """Rank across candidates separately at each anchor. Do not optimize over weights."""
    ranks = {k: rankdata(x, method="average", axis=0) / len(x) for k, x in base.items()}
    combinations = {
        "chem_only": ["chemberta", "assay"],
        "omit_tau": ["cg_separate", "chemberta"],
        "omit_bert": ["cg_separate", "assay"],
    }
    for prefix, label in {
        "cg_separate": "fusion",
        "cg_conditional": "joint_mix",
        "cg_direct": "measured_mix",
        "cg_reference": "reference_mix",
        "prefix": "prefix_mix",
    }.items():
        if prefix in ranks:
            combinations[label] = [prefix, "chemberta", "assay"]
    return {
        **base,
        **{
            k: np.mean([ranks[z] for z in cols], axis=0)
            for k, cols in combinations.items()
            if set(cols) <= set(ranks)
        },
    }


def calculate(panel, data, vectors):
    scores = blend(pairwise(panel, data, vectors))
    if not all(
        x.shape == ((~panel.anchor).sum(), 2) and np.isfinite(x).all()
        for x in scores.values()
    ):
        raise ValueError("Pair grid")
    trial = panel[~panel.anchor].key.to_numpy()
    anchors = panel[panel.anchor].key.to_numpy()
    full = pd.DataFrame(
        {
            "parent": np.repeat(trial, 2),
            "anchor": np.tile(anchors, len(trial)),
            **{k: x.ravel() for k, x in scores.items()},
        }
    )
    return full, pd.DataFrame(
        {"parent": trial, **{k: x.max(axis=1) for k, x in scores.items()}}
    )


def cells(d, panel):
    meta = pd.read_csv(folder(d) / "contexts.csv", keep_default_na=False)
    with np.load(folder(d) / "cellgemma.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["hashes"], meta["hash"])
        hidden = z["states"]
    audit(meta, hidden)
    bits = unpack(hidden).astype(float)
    x = {}
    for state, part in meta.groupby("state"):
        ix = part.reset_index().set_index("key")["index"]
        for i, k in [(1, "cg_" + state), (0, "prefix")]:
            if i == 0 and state != "separate":
                continue
            x[k] = bits[ix.loc[panel.key], i] - bits[ix["blank"], i]
    return x


def choices(df, k):
    if not df.parent.is_unique or not np.isfinite(df[list(METHODS)].values).all():
        raise ValueError("Missing item")
    return {
        label: df.sort_values([key, "parent"], ascending=[False, True])
        .parent.iloc[:k]
        .tolist()
        for key, label in METHODS.items()
    }


def freeze(d, write):
    panel = held(d)
    t = therapy(d)
    root = folder(d)
    check = pd.read_csv(root / "trial_inputs.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(panel.astype(str), check)
    data, a = features(panel)
    if a.unknown.sum():
        raise ValueError("Unknown SMILES token")
    save(root / "chemistry.csv", a, write)
    archive = root / "chemistry.npz"
    if write:
        np.savez_compressed(archive, **data)
    with np.load(archive, allow_pickle=False) as snap:
        for key, v in data.items():
            np.testing.assert_array_equal(v, snap[key])
    m = links()
    save(root / "mechanisms.csv", m[m.key.isin(panel.key)], write)
    link, score = calculate(panel, data, cells(d, panel))
    save(root / "pair_scores.csv", link, write)
    orig = pd.read_csv(
        t / "molecules.csv", float_precision="round_trip", keep_default_na=False
    )
    u = orig.merge(score, on="parent", validate="1:1")
    if set(u.parent) != set(orig.parent) or set(panel[panel.anchor].key) != set(
        ANCHORS[d]
    ):
        raise ValueError("Comparison drift")
    save(root / "scores.csv", u, write)
    primary = choices(u, SLOTS[d])
    trial = round_dir(d)
    save(
        trial / "round.json",
        {
            "title": NAMES[d] + " · transfer from two reference interventions",
            "endpoint": "Favorable primary contrast with placebo on a fixed endpoint with two-sided P below 0.05 or a 95% interval excluding no effect.",
            "design": "Retrospective transfer using representations of compounds and disease states. Same trials as the small molecule comparison. No credit for approval, trial phase or target annotation.",
            "source": "research/treatment/transfer/PROTOCOL.md",
        },
        write,
    )
    save(trial / "picks.json", primary, write)
    p = primary[METHODS[PRIMARY]]
    print(
        d,
        "assay overlap",
        int(a.tau_train.sum()),
        "of",
        len(a),
        "primary",
        u.set_index("parent").loc[p].name.tolist(),
        flush=True,
    )
    return u


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for d in PROJECTS:
        freeze(d, args.write)
