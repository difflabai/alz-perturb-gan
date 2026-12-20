"""Record independent signed first-gene probabilities for each tissue and blood state."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import blood_first as bf
import context_forward as cf
import everyday_screen as es
import multi_inputs as mi
from everyday_screen import HERE, OUT, cd, read, save, stamp

TISSUE = cd.CONTEXTS
BLOOD = ("vehicle", *(s for s in bf.ba.STATES if s not in ("tissue", "vehicle")))
KEYS = [*TISSUE, *BLOOD]
INPUTS = [
    "everyday/source.json",
    "everyday_infer.py",
    "multi_inputs.py",
    "blood_first.py",
    "blood_data.py",
    "blood_axes.py",
    "context_forward.py",
    "../generate.py",
    "context/prompts.csv.gz",
    "multi/vocabulary.csv.gz",
    "blood/inputs.csv.gz",
    "blood/forecast.json",
]


def tables():
    es.frozen()
    return read(OUT / "panel.csv"), read(HERE / "multi/tokens.csv.gz"), bf.ba.frozen()


def records(panel, model):
    if (
        model.name != bf.SNAPSHOT
        or stamp(model / bf.GLOBAL)
        != json.loads((bf.B / "data.json").read_text())["sources"][bf.GLOBAL]
    ):
        raise ValueError("Wrong snapshot")
    examples = read(cd.OUT / "prompts.csv.gz")
    for state, key, h, s in cf.prompts(panel, cd.OUT, model):
        if (
            key == "blank"
            and h
            != examples[
                (examples.state == state) & (examples.key == key)
            ].prompt_hash.item()
        ):
            raise ValueError("Tissue drift")
        yield state, key, h, s
    templates = read(bf.B / "inputs.csv.gz")
    profiles = read(bf.B / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    shift = pd.Series(json.loads((model / bf.GLOBAL).read_text())).loc[profiles.index]
    for state in BLOOD:
        col = profiles[state]
        src = bf.ranked(col)
        baseline = bf.ranked((col + shift).clip(lower=0))
        for key, name, smiles, level in [
            (bf.BLANK, "none", "", 0),
            *((r.key, r.name, r.smiles, r.um) for r in panel.itertuples()),
        ]:
            s = bf.text(name, smiles, level, src, baseline)
            h = cf.digest(s)
            if (
                key == bf.BLANK
                and h
                != templates[
                    (templates.state == state) & (templates.inchikey == bf.BLANK)
                ].prompt_hash.item()
            ):
                raise ValueError("Blood drift")
            yield state, key, h, s


def sources():
    return {k: stamp(HERE / k) for k in INPUTS}


def frozen():
    panel, tissue, blood = tables()
    m = json.loads((OUT / "forecast.json").read_bytes())
    if (
        m["source"] != sources()
        or m["stats"] != stamp(OUT / "probabilities.csv.gz")
        or m["environment"]["model"] != bf.SNAPSHOT
    ):
        raise ValueError("Invalid input receipt")
    stats = read(OUT / "probabilities.csv.gz")
    keys = [bf.BLANK, *panel.key]
    if (
        stats.state.unique().tolist() != KEYS
        or stats.duplicated(["state", "key"]).any()
    ):
        raise ValueError("Lost states")
    out = {}
    for state in KEYS:
        if stats[stats.state == state].key.tolist() != keys:
            raise ValueError("Wrong forecast rows")
        with np.load(OUT / "inference" / (state + ".npz"), allow_pickle=False) as f:
            v = f["signed"]
        if (
            v.dtype != np.float32
            or v.shape != (len(keys), len(tissue if state in TISSUE else blood))
            or bf.data_hash(v) != m["vectors"][state]
        ):
            raise ValueError("Wrong forecast")
        out[state] = v.astype(float)
    return out


@torch.inference_mode()
def run(model, device, check, inspect_only=False):
    panel, tissue, blood = tables()
    mi.verify()
    rows = list(records(panel, model))
    if list(dict.fromkeys(k for k, *_ in rows)) != KEYS or len(rows) != len(KEYS) * (
        len(panel) + 1
    ):
        raise ValueError("Missing prompt")
    if inspect_only:
        print(
            "Verified",
            len(panel),
            "drugs",
            len(rows),
            "prompts",
            len(tissue),
            len(blood),
        )
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    archive = OUT / "inference"
    if not check:
        archive.mkdir(exist_ok=True, parents=True)
    stats = []
    hashes = {}
    for state in KEYS:
        block = [r for r in rows if r[0] == state]
        if [z[1] for z in block] != ["blank", *panel.key]:
            raise ValueError("Wrong panel")
        genes = tissue.gene.tolist() if state in TISSUE else blood.index.to_list()
        vocab = bf.sign_vocab(tok, genes, block[0][-1])
        mat = []
        for j, (group, key, h, s) in enumerate(block):
            values, details = bf.infer(net, tok, s, vocab, device, j < 2)
            stats.append(dict(state=group, key=key, prompt_hash=h, **details))
            mat.append(values)
        x = np.stack(mat)
        hashes[state] = bf.data_hash(x)
        dest = archive / (state + ".npz")
        if check:
            with np.load(dest, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["signed"], x)
        else:
            np.savez_compressed(dest, signed=x)
        print(state, len(stats), "prompts", len(genes), "genes", flush=True)
    save("probabilities.csv.gz", pd.DataFrame(stats), check)
    save(
        "forecast.json",
        {
            "source": sources(),
            "stats": stamp(OUT / "probabilities.csv.gz"),
            "environment": env,
            "vectors": hashes,
        },
        check,
    )
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    run(a.model, a.device, a.check, a.inspect)
