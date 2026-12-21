"""Extend the locked two-position CellGemma study to eligible additional drugs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import comparators_panel as prep
    from comparators_panel import HERE, D, P, publish, read, stamp
with local_imports():
    import second_gene as f
    from second_gene import STATES, bf, mi
require_local(prep, f, bf, mi)
FILES = [P / "inputs.json", f.P / "receipts.json", HERE / "comparators_infer.py"]


def data():
    _, _, panel = prep.frozen()
    old, tissue, values = f.frozen()
    prior = read(f.P / "diagnostics.csv")
    cols = ["state", "key"]
    hashes = prior.set_index(cols, verify_integrity=True).prompt_hash.to_dict()
    keys = ["blank", *panel.key]
    if len(set(keys)) != len(keys) or not 1 < len(set(keys) - set(old)):
        raise ValueError("Missing new compounds")
    return keys, panel, tissue, old, values, hashes


def receipt():
    return {str(x.relative_to(HERE)): stamp(x) for x in [*FILES, P / "diagnostics.csv"]}


def frozen():
    keys, _, tissue, prior, values, hashes = data()
    m = json.loads((P / "predictions.json").read_bytes())
    stats = read(P / "diagnostics.csv")
    if (
        m["keys"] != keys
        or m["files"] != receipt()
        or len(stats) != len(keys) * len(STATES)
        or stats.prompt_hash.nunique() != len(stats)
    ):
        raise ValueError("Different prompt list")
    out = {}
    for state in STATES:
        sub = stats[stats.state.eq(state)]
        with np.load(P / (state + ".npz"), allow_pickle=False) as z:
            a = z["vectors"]
        f.verify(a, sub, keys, tissue)
        if bf.data_hash(a) != m["digests"][state]:
            raise ValueError("Mismatched response")
        for i, row in enumerate(sub.itertuples()):
            if (row.key in prior) != row.reused:
                raise ValueError("Coverage")
            if row.reused:
                if row.prompt_hash != hashes[state, row.key]:
                    raise ValueError("Changed prompt")
                np.testing.assert_array_equal(a[i], values[state][prior.index(row.key)])
            if (not row.reused or row.key == "blank") and not row.confirmed:
                raise ValueError("Unconfirmed drug")
        out[state] = a.astype(float)
    return keys, tissue, out


@torch.inference_mode()
def run(model, device, check, inspect):
    keys, panel, tissue, old, values, hashes = data()
    if model.name != bf.SNAPSHOT:
        raise ValueError("Unexpected model")
    prompts = list(f.f.cf.prompts(panel, prep.cd.OUT, model))
    if [k for s, k, h, t in prompts] != keys * 4 or len(
        {h for s, k, h, t in prompts}
    ) != len(prompts):
        raise ValueError("Prompt order or diversity")
    for state, key, h, t in prompts:
        if key in old and h != hashes[state, key]:
            raise ValueError("Prior prompt mismatch")
    print(D, len(keys), len(set(keys) - set(old)), "new molecules", flush=True)
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    prior = json.loads((f.P / "receipts.json").read_bytes())
    if prior["environment"] != env:
        raise ValueError("Different run settings")
    P.mkdir(exist_ok=True)
    stats = []
    digests = {}
    for state in STATES:
        batch = [r for r in prompts if r[0] == state]
        vocab = bf.sign_vocab(tok, tissue.gene.tolist(), batch[0][3])
        vectors = []
        for tag, key, h, text in batch:
            old_key = key in old
            run_again = not old_key or key == "blank"
            if old_key:
                v = values[state][old.index(key)].astype(np.float32)
            info = {}
            if run_again:
                y, info = f.infer(net, tok, text, vocab, device)
                if old_key:
                    np.testing.assert_array_equal(y, v)
                else:
                    v, extra = f.infer(net, tok, text, vocab, device)
                    np.testing.assert_array_equal(y, v)
                    if info != extra:
                        raise ValueError("Not reproducible")
            stats.append(
                dict(
                    state=tag,
                    key=key,
                    prompt_hash=h,
                    reused=old_key,
                    confirmed=run_again,
                    **info,
                )
            )
            vectors.append(v)
        a = np.stack(vectors)
        f.verify(a, pd.DataFrame(stats[-len(batch) :]), keys, tissue)
        dest = P / (state + ".npz")
        if check:
            with np.load(dest, allow_pickle=False) as z:
                np.testing.assert_array_equal(a, z["vectors"])
        else:
            np.savez_compressed(dest, vectors=a)
        digests[state] = bf.data_hash(a)
        print(
            D,
            state,
            len(batch),
            "complete",
            round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
            "GiB",
            flush=True,
        )
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    publish(
        P / "predictions.json",
        {"environment": env, "keys": keys, "files": receipt(), "digests": digests},
        check,
    )
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if a.model:
        run(**vars(a))
    elif a.check:
        frozen()
    else:
        p.error("Supply the pinned model or --check to replay the archive.")
