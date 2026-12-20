"""Predict signed first-gene responses at both fixed amounts. No treated plates here."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import context_forward as cf
import multi_first as mf
from repeat_roster import HERE, OUT, PLAN, ROOT, D, read, save


def inputs(model):
    cf.cd.frozen()
    genes = read(HERE / "multi/tokens.csv.gz")
    genes = genes[
        genes.gene.isin(read(ROOT / "repurpose/contrasts.csv.gz").gene)
    ].reset_index(drop=True)
    panel = (
        read(OUT / "pairs.csv")
        .dropna()
        .rename(columns={"tag": "item", "key": "drug", "pert_dose": "um"})
    )
    panel["key"] = panel["item"]
    if not panel.um.map(lambda x: float(f"{x:g}") == x).all():
        raise ValueError("Unexpected rounding")
    a = list(cf.prompts(panel, cf.OUT, model))
    t = pd.DataFrame([row[:3] for row in a], columns=["state", "tag", "prompt_hash"])
    if (
        list(t.state.unique()) != list(cf.cd.CONTEXTS)
        or t.duplicated(["state", "tag"]).any()
        or t.prompt_hash.duplicated().any()
        or not t.groupby("tag").size().eq(4).all()
    ):
        raise ValueError("Duplicate or missing context")
    return t, genes, [s[-1] for s in a]


def receipt():
    return {
        str(p.relative_to(HERE)): cf.stamp(p)
        for p in [
            HERE / "REPEAT_PLAN.md",
            HERE / "repeat_cell.py",
            HERE / "context_forward.py",
            HERE / "multi_first.py",
            HERE / "context/profiles.json",
            HERE / "multi/tokens.csv.gz",
            OUT / "pairs.csv",
            OUT / "allocation.csv.gz",
        ]
    }


def vectors():
    meta = json.loads((OUT / "cell.json").read_text())
    if meta["inputs"] != receipt() or meta["plan"] != PLAN:
        raise ValueError("CellGemma inputs changed")
    for f, d in meta["outputs"].items():
        if cf.stamp(OUT / f) != d:
            raise ValueError("Changed output")
    with np.load(OUT / "signed.npz", allow_pickle=False) as data:
        x = data["x"]
        genes = data["genes"]
        tags = data["tags"]
    return pd.DataFrame(x, index=tags, columns=genes)


@torch.inference_mode()
def run(model, cache, device, check, prepare):
    t, g, strings = inputs(model)
    save("prompts.csv.gz", t, check)
    print(D, len(g), len(t), flush=True)
    if prepare:
        return
    tok, net, env = mf.load(model, device)
    vocab = mf.sign_vocab(tok, g.gene, strings[0])
    np.testing.assert_array_equal(vocab[0], g.token.to_numpy())
    base = {
        "plan": PLAN,
        "inputs": receipt(),
        "system": env,
        "signs": vocab[1],
        "stop": vocab[2],
    }
    mf.initialize(cache, base)
    begin = time.monotonic()
    stats = []
    values = []
    for i, r in t.iterrows():
        h = r.prompt_hash
        f = cache / (h + ".npz")
        check_cache = r.tag == "blank" or i % 99 == 1
        if not f.exists():
            v, q = mf.infer(net, tok, strings[i], vocab, device, check_cache)
            tmp = f.with_suffix(".partial")
            with tmp.open("wb") as handle:
                np.savez(handle, x=v, meta=json.dumps({"hash": h, "audit": q}))
            tmp.replace(f)
        with np.load(f, allow_pickle=False) as a:
            v = a["x"]
            data = json.loads(str(a["meta"]))
        if (
            data["hash"] != h
            or v.shape != (len(g),)
            or not np.isfinite(v).all()
            or check_cache != ("direct_cosine" in data["audit"])
        ):
            raise ValueError(h)
        stats.append(dict(r, **data["audit"], vector=mf.raw_array(v)))
        values.append(v)
        if i % 32 == 0:
            print(
                i + 1, len(t), r.state, round(time.monotonic() - begin, 1), flush=True
            )
    save("calls.csv.gz", pd.DataFrame(stats), check)
    first = None
    states = []
    for name in cf.cd.CONTEXTS:
        ix = t.index[t.state == name]
        z = t.loc[ix]
        if z.tag.iloc[0] != "blank":
            raise ValueError("Wrong offset")
        tags = z.tag.to_numpy()[1:].astype(str)
        if first is not None:
            np.testing.assert_array_equal(first, tags)
        else:
            first = tags
        x = np.stack([values[i] for i in ix]).astype(float)
        states.append(x[1:] - x[0])
    import io

    stream = io.BytesIO()
    np.savez(
        stream,
        x=np.mean(states, axis=0).astype("float32"),
        genes=g.gene.to_numpy().astype(str),
        tags=first,
    )
    save("signed.npz", stream.getvalue(), check)
    base["outputs"] = {
        name: cf.stamp(OUT / name)
        for name in ["calls.csv.gz", "prompts.csv.gz", "signed.npz"]
    }
    save("cell.json", base, check)
    print(vectors().shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
