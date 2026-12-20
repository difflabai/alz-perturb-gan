"""Run signed CellGemma predictions for each held drug, before scoring any counts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import blood_first as bf
from spin_screen import HERE, ROOT, D, load, read, save, stamp
from spin_screen import frozen as medicines

STUDIES = tuple(bf.ba.bd.TRAIN)
BASE = "vehicle"
KEYS = [
    BASE,
    *[f"{n}_{k}" for n in STUDIES for k in ("generated", "direct", "projected")],
]
SOURCES = [
    "spin/source.json",
    "spin_infer.py",
    "blood_first.py",
    "blood/profiles.csv.gz",
    "blood/forecast.json",
    "../generate.py",
]


def rows(model, drug, axes):
    if (
        model.name != bf.SNAPSHOT
        or stamp(model / bf.GLOBAL)
        != json.loads((bf.B / "data.json").read_text())["sources"][bf.GLOBAL]
    ):
        raise ValueError("Unexpected snapshot")
    genes = read(bf.B / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    if not genes.index.equals(axes.index):
        raise ValueError("Gene order changed")
    extra = pd.Series(json.loads((model / bf.GLOBAL).read_text())).loc[genes.index]
    previous = read(bf.B / "inputs.csv.gz")
    for state in KEYS:
        x = genes[state]
        src = bf.ranked(x)
        neutral = bf.ranked((x + extra).clip(lower=0))
        if len(src.split()) != 1000 or len(neutral.split()) != 1000:
            raise ValueError("Incomplete prompt")
        group = [
            (bf.BLANK, "none", "", 0),
            *((r.inchikey, r.drug, r.SMILES, 1) for r in drug.itertuples()),
        ]
        for k, name, structure, dose in group:
            s = bf.text(name, structure, dose, src, neutral)
            h = hashlib.sha256(s.encode()).hexdigest()
            if (
                k == bf.BLANK
                and previous.loc[
                    (previous.state == state) & (previous.inchikey == k), "prompt_hash"
                ].item()
                != h
            ):
                raise ValueError("Unexpected blank")
            yield state, k, s, h


def receipt():
    return {k: stamp(HERE / k) for k in SOURCES}


def frozen():
    drug = medicines()
    m = json.loads((ROOT / "forecast.json").read_text())
    if (
        m["sources"] != receipt()
        or m["stats"] != stamp(ROOT / "stats.csv.gz")
        or m["model"]["model"] != bf.SNAPSHOT
    ):
        raise ValueError("Forecast changed")
    keys = [bf.BLANK, *drug.inchikey]
    q = load("stats.csv.gz")
    if len(q) != len(keys) * len(KEYS):
        raise ValueError("Lost inputs")
    out = {}
    axes, _c, old = bf.frozen()
    for state in KEYS:
        if q.loc[q.state == state, "inchikey"].to_list() != keys:
            raise ValueError("Wrong inputs")
        with np.load(ROOT / "inference" / (state + ".npz"), allow_pickle=False) as f:
            z = f["signed"]
        if (
            z.shape != (len(keys), len(axes))
            or z.dtype != np.float32
            or not np.isfinite(z).all()
            or bf.data_hash(z) != m["hashes"][state]
        ):
            raise ValueError("Bad archive")
        np.testing.assert_array_equal(z[0], old[state][-1])
        out[state] = z.astype(float)
    return axes, drug, out


@torch.inference_mode()
def run(model, device, check, inspect=False):
    axes, _c, old = bf.frozen()
    drug = medicines()
    inputs = list(rows(model, drug, axes))
    if len(inputs) != (len(drug) + 1) * len(KEYS):
        raise ValueError("Bad roster")
    print(D, len(inputs), "prompts", len(axes), "genes", flush=True)
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    vocab = bf.sign_vocab(tok, axes.index, inputs[0][2])
    record = []
    hashes = {}
    for state in KEYS:
        a = []
        for tag, k, s, h in inputs:
            if state != tag:
                continue
            values, info = bf.infer(net, tok, s, vocab, device, len(a) < 2)
            if k == bf.BLANK:
                np.testing.assert_array_equal(values, old[state][-1])
            record.append(dict(state=state, inchikey=k, prompt_hash=h, **info))
            a.append(values)
            if len(a) % 30 == 0:
                print(D, state, len(a), len(record), flush=True)
        mat = np.stack(a)
        target = ROOT / "inference" / (state + ".npz")
        hashes[state] = bf.data_hash(mat)
        if check:
            with np.load(target, allow_pickle=False) as f:
                np.testing.assert_array_equal(mat, f["signed"])
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(target, signed=mat)
    save("stats.csv.gz", pd.DataFrame(record), check)
    save(
        "forecast.json",
        {
            "sources": receipt(),
            "model": env,
            "hashes": hashes,
            "stats": stamp(ROOT / "stats.csv.gz"),
        },
        check,
    )
    frozen()
    print("Matched previous blank for", len(KEYS), "contexts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    run(a.model, a.device, a.check, a.inspect)
