"""Compare two token streams with the same frozen weights and replay the ALZ regressors."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase

import recheck_material as mat
from three_base import HERE, D, save, stamp, table

P = mat.P
SAVED = P / "vectors.npz"
TRAIN = mat.ids.N.parents[1] / "paper_watch/drug_screen"
MODEL = TRAIN / "results/network.npz"
ROSTER = TRAIN / "results/held_out_predictions.csv"
LEGACY = HERE.parent / "transfer"
FILES = [
    LEGACY / "chemical.py",
    LEGACY / "sources.sha256",
    TRAIN / "structures.py",
    ROSTER,
    MODEL,
    P / "materials.json",
    HERE / "recheck_chem.py",
]


def load():
    # original_screens also has a module named structures. Require the correct source for each.
    paths = [str(LEGACY), str(HERE.parent / "human_targets"), str(TRAIN)]
    saved = sys.path.copy()
    prior = sys.modules.pop("structures", None)
    try:
        sys.path[:0] = paths
        import chemical

        if (
            Path(chemical.__file__).resolve() != LEGACY / "chemical.py"
            or chemical.DRUG_SCREEN.resolve() != TRAIN
        ):
            raise ValueError("Unexpected neural model")
        return chemical
    finally:
        sys.path[:] = saved
        if prior is not None:
            sys.modules["structures"] = prior


def digest(values):
    return {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in values.items()}


def token_hash(items):
    return hashlib.sha256(np.array(items, dtype="<i4").tobytes()).hexdigest()


@torch.inference_mode()
def forward(t):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    chem = load()
    net, vocab, raw = chem.roberta()
    if chem.TRAINED != stamp(MODEL):
        raise ValueError("Unrecognized trained model")
    training = table(ROSTER)
    memory = set(training.parent)
    trainkeys = {Chem.MolToInchiKey(Chem.MolFromSmiles(m))[:14] for m in memory}

    def encode(tokens):
        if (
            not 2 < len(tokens) <= 512
            or tokens[0] != vocab["[CLS]"]
            or tokens[-1] != vocab["[SEP]"]
        ):
            raise ValueError("Check molecular tokens")
        out = net(input_ids=torch.tensor([tokens]), return_dict=True).last_hidden_state
        return out[0, 1:-1].mean(0).numpy()

    a, b, r, rows = [], [], [], []
    for row in t.itertuples():
        coded = chem.tokenize(row.smiles, vocab)
        released = raw.encode(row.smiles)
        missing = coded.count(vocab["[UNK]"])
        w = encode(coded)
        u = encode(released.ids)
        if released.ids == coded:
            np.testing.assert_array_equal(w, u)
        a.append(w)
        b.append(u)
        parent = chem.parent_structure(row.smiles)
        if parent:
            mol = Chem.MolFromSmiles(parent)
            fp = chem.FINGERPRINT.GetFingerprintAsNumPy(mol)
            if not fp.any():
                raise ValueError("Empty fingerprint")
        else:
            fp = np.zeros(2048, np.uint8)
        r.append(fp)
        rows.append(
            {
                "key": row.key,
                "atom": token_hash(coded),
                "published": token_hash(released.ids),
                "atom_len": len(coded) - 2,
                "published_len": len(released.ids) - 2,
                "missing": missing,
                "lossless": "".join(released.tokens[1:-1]) == row.smiles,
                "same": coded == released.ids,
                "parent": parent,
                "neural_known": parent in memory,
                "connectivity_seen": row.key[:14] in trainkeys,
            }
        )
    q = pd.DataFrame(rows)
    for mode in ("atom", "published"):
        q[mode + "_collision"] = q[mode].duplicated(keep=False)
    h, g = chem.trained(np.stack(r))
    if h.shape != (3, len(q), 16) or g.shape != (len(q), 4):
        raise ValueError("Different tau networks")
    out = {
        "atom": np.stack(a),
        "published": np.stack(b),
        "tau": h.transpose(1, 0, 2).reshape(len(q), 48),
        "readouts": g,
    }
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite neural response")
    return out, q


def meta(arr):
    return {
        "input": {f.name: stamp(f) for f in FILES},
        "tokenization": stamp(P / "tokens.csv"),
        "states": digest(arr),
    }


def frozen():
    t = mat.frozen()
    q = table(P / "tokens.csv")
    with np.load(SAVED, allow_pickle=False) as db:
        np.testing.assert_array_equal(t.key, db["keys"])
        a = {k: db[k] for k in ["atom", "published", "tau", "readouts"]}
    if json.loads((P / "network.json").read_text()) != meta(a) or not np.array_equal(
        q.key, t.key
    ):
        raise ValueError("Neural input or output changed")
    return t, a, q


def run(check):
    t = mat.frozen()
    with rdBase.BlockLogs():
        arr, q = forward(t)
    save(P / "tokens.csv", q, check)
    save(P / "network.json", meta(arr), check)
    if not check:
        np.savez_compressed(SAVED, keys=t.key.to_numpy(str), **arr)
    _, b, _ = frozen()
    for k in b:
        np.testing.assert_array_equal(arr[k], b[k])
    print(
        D,
        len(t),
        q[
            [
                "lossless",
                "same",
                "missing",
                "atom_collision",
                "published_collision",
                "neural_known",
                "connectivity_seen",
            ]
        ]
        .sum()
        .to_dict(),
        q.parent.eq("").sum(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
