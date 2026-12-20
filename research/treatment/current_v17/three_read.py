"""Align independent assay rows and compute fixed neural and laboratory similarities."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import three_base as base
import three_net as net
from three_base import ALL, AMOUNT, HERE, STUDY, B, D, L, N, P, save, stamp, table

OTHER = [a for a in ALL if a != STUDY]
LIMIT = {"air": 1.96, "bone": 30.0, "neuron": 1.0}
TAGS = {"air": "copd", "bone": "osteo", "neuron": "alz"}
REPOS = {key: root / "current_v17" for key, root in zip(ALL, [L, B, N], strict=True)}
RAW = {
    "air": L / "second_donor/paired.csv",
    "bone": REPOS["bone"] / "osteoblasts/all_parents.csv",
    "neuron": REPOS["neuron"] / "first/panel.csv",
    "counts": REPOS["neuron"] / "warnings/inputs/coverage.csv",
    "images": REPOS["neuron"] / "warnings/inputs/jump.csv.gz",
    "rna": N / "wider_tests/vectors.csv.gz",
}
RISK = {k: k + "_risk" for k in ALL}
FLAG = {k: k + "_flag" for k in ALL}
NEURAL = ["reference", "direct", "projected", "generated"]
CELLS = [*NEURAL, *[a + " generated" for a in OTHER], "bone5"]
ASSAY = ["Other " + k for k in OTHER] + ["Mean percentile", "Two assay regression"]
CHEM = ["Chemistry neighbors", "Chemistry ridge"]
LAB = ["Image ridge", "RNA ridge", "Count at 3.33", "Count at 10"]
GEMMA = ["CellGemma " + name for name in CELLS[:-1]]
FEATURES = ASSAY + CHEM + LAB + GEMMA
AUX = ["Other " + k + " indicator" for k in OTHER] + [
    "Max percentile",
    "CellGemma bone5",
]
LABS = ["image", "rna", "low", "high"]
META = ["key", "id", "fold", "fraction"]


def take(t, file, ix="key"):
    rows = table(RAW[file]).set_index(ix, verify_integrity=True)
    if not t[ix].isin(rows.index).all():
        raise ValueError("Unmatched assay record")
    return rows.loc[t[ix]].reset_index(drop=True)


def matched(t):
    a, b, n = [take(t, k, "entry" if k == "air" else "key") for k in ALL]
    x = t[["key", "entry", "name", "family", "fold", "order"]].copy()
    x[["donor1", "donor2a"]] = a[["donor1", "donor2a"]]
    x[["maximum", "minimum", "n"]] = b[["maximum", "minimum", "n"]]
    x[["viability1", "viability2"]] = n[["viability1", "viability2"]]
    if (
        not b.um.eq(2.5).all()
        or not b.n.eq(b.positions).all()
        or (b.maximum < b.minimum).any()
        or not b.smiles.equals(t.bone_smiles)
        or not n.name.equals(t.neuron_name)
        or not np.isfinite(x.iloc[:, 6:].to_numpy(float)).all()
    ):
        raise ValueError("Incomplete assay")
    x["air_risk"] = -x[["donor1", "donor2a"]].min(1)
    x["bone_risk"] = x.maximum
    x["neuron_risk"] = -x[["viability1", "viability2"]].min(1)
    for k in ALL:
        x[FLAG[k]] = x[RISK[k]] > LIMIT[k]
    np.testing.assert_array_equal(x.air_flag, a.either_low)
    np.testing.assert_array_equal(x.bone_flag, b.warn)
    return x


def chemistry(t):
    fg = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fp = [fg.GetFingerprint(Chem.MolFromSmiles(z)) for z in t.smiles]
    return np.array([DataStructs.BulkTanimotoSimilarity(q, fp) for q in fp])


def cosine(v):
    if np.isinf(v).any() or not (np.isnan(v).all(1) | np.isfinite(v).all(1)).all():
        raise ValueError("Partial vector")
    z = np.nan_to_num(v)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    u = np.divide(z, norm, out=np.zeros_like(z, dtype=float), where=norm > 0)
    if not np.array_equal((norm[:, 0] > 0), np.isfinite(v).all(1)):
        raise ValueError("Zero vector")
    return u @ u.T


def lab(t):
    a = take(t, "counts")
    if not a.um.eq(5).all():
        raise ValueError("RNA amount")
    images = (
        table(RAW["images"])
        .set_index("jump", verify_integrity=True)
        .reindex(a.jump)
        .to_numpy(float)
    )
    raw = table(RAW["rna"]).query('pool=="near"').drop(columns="pool")
    rna = raw.set_index("key", verify_integrity=True).reindex(t.key).to_numpy(float)
    out = {"chemical": chemistry(t)}
    np.testing.assert_allclose(
        np.linalg.norm(images, axis=1), a.length, atol=1.0e-10, equal_nan=True
    )
    for k, b, h in [("image", images, 737), ("rna", rna, 978)]:
        if b.shape != (len(a), h) or not np.array_equal(np.isfinite(b).all(1), a[k]):
            raise ValueError("Incomplete " + k)
        out[k] = cosine(b)
    for k in ("low", "high"):
        if not np.array_equal(a[k].notna(), a["n_" + k] >= 2):
            raise ValueError("A549 coverage")
    q = a[["jump", "lines", "n_low", "n_high", "image", "rna", "low", "high"]].copy()
    obs = np.column_stack([q.image, q.rna, q.low.notna(), q.high.notna()]).astype(float)
    return q, out, obs


def read_context(t, study):
    root = REPOS[study]
    c = root / "three/cell"
    a = table(c / "prompts.csv.gz")
    receipt = json.loads((c / "receipt.json").read_text())
    amts = (5.0, 2.5) if study == "bone" else (5.0,)
    setup = receipt["setup"]
    if (
        setup["study"] != TAGS[study]
        or setup["amounts"] != list(amts)
        or setup["model"]["revision"] != net.cf.cd.REVISION
        or setup["files"]["prompts.csv.gz"] != stamp(c / "prompts.csv.gz")
        or setup["files"]["inputs.json"] != stamp(root / "three/inputs.json")
        or stamp(root / "three/keys.csv") != stamp(P / "keys.csv")
        or setup["files"]["three_net.py"] != stamp(HERE / "three_net.py")
        or not receipt["verified"]
        or not set(a.prompt_hash[a.key == "blank"]) <= set(receipt["verified"])
    ):
        raise ValueError("Changed tissue source")
    if list(net.STATES) != NEURAL:
        raise ValueError("Changed states")
    with np.load(c / "states.npz", allow_pickle=False) as db:
        np.testing.assert_array_equal(db["hashes"], a.prompt_hash.to_numpy(str))
        bits = db["states"]
    with patch.object(net, "AMOUNTS", amts):
        net.validate(a, t)
        if receipt["checks"] != net.checks(a, bits):
            raise ValueError("Changed neural states")
    return a, bits


def cell(t):
    values = {}
    prefixes = {}
    for k in ALL:
        a, b = read_context(t, k)
        for amount, g in a.groupby("amount", sort=False):
            z = net.cf.unpack(b[g.index]).reshape(4, len(t) + 1, 2, -1)
            if amount == 5:
                prefixes[k] = z[0, :, 0].astype(float)
            delta = z[:, :, 1].astype(float)
            delta = delta[:, 1:] - delta[:, [0]]
            delta[1:] -= delta[:1].copy()
            if k == "bone" and amount == 5:
                values["bone5"] = cosine(delta[0])
            if AMOUNT[k] == amount:
                if k == STUDY:
                    for label, r in zip(NEURAL, delta, strict=True):
                        values[label] = cosine(r)
                else:
                    values[k + " generated"] = cosine(delta[-1])
    meta = {}
    for i, k in enumerate(ALL):
        for j in ALL[:i]:
            x, y = prefixes[k], prefixes[j]
            v = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
            if not np.isfinite(v).all() or v.min() < 0.999:
                raise ValueError("Changed treatment prefix")
            meta[k + "-" + j] = {
                "min": float(v.min()),
                "same": int((x == y).all(1).sum()),
            }
    if set(values) != set(CELLS):
        raise ValueError("Missing neural model")
    return values, meta


def receipt():
    f = {k: stamp(p) for k, p in RAW.items()}
    for p in (
        "THREE_FIT_PLAN.md",
        "three_read.py",
        "three_net.py",
        "three_base.py",
        "three/keys.csv",
        "three/inputs.json",
        "three/panel.csv.gz",
    ):
        f[p] = stamp(HERE / p)
    return f


def locked():
    t = base.frozen()
    if json.loads((P / "panel.json").read_text()) != receipt():
        raise ValueError("Changed panel")
    x = table("panel.csv.gz")
    q, mat, obs = lab(t)
    pd.testing.assert_frame_equal(
        x, pd.concat([matched(t), q], axis=1), check_exact=True, check_dtype=False
    )
    return t, x, mat, obs


def run(check, validate):
    t = base.frozen()
    values, _, _ = lab(t)
    x = pd.concat([matched(t), values], axis=1)
    save("panel.csv.gz", x, check)
    save("panel.json", receipt(), check)
    locked()
    print(D, len(t), "verified input rows", flush=True)
    if validate:
        _, m = cell(t)
        print(D, m, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--validate", action="store_true")
    run(**vars(p.parse_args()))
