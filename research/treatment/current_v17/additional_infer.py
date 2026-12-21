"""Repeat CellGemma inference for the clinical roster and verify previously stored responses."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_panel as prep
    import metabolic_infer as prior
    from additional_panel import HERE, D, P, publish, read, stamp
with local_imports():
    import active_receipts
    import second_gene as f
    from second_gene import STATES, bf, mi
require_local(prep, prior, f, bf, mi, active_receipts)
FILES = [
    P / "inputs.json",
    prior.P / "predictions.json",
    HERE / "additional_infer.py",
    HERE / "second_gene.py",
    HERE / "active_receipts.py",
]


def data():
    _, _, panel = prep.frozen()
    old, tissue, values = prior.frozen()
    archive = read(prior.P / "diagnostics.csv")
    cols = ["state", "key"]
    hashes = archive.set_index(cols, verify_integrity=True).prompt_hash.to_dict()
    keys = ["blank", *panel.key]
    if (
        len(set(keys)) != len(keys)
        or len(keys) != 6
        or set(keys) & set(old) != {"blank", "CHEMBL2048484"}
    ):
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
        or m["environment"]
        != json.loads((f.P / "receipts.json").read_bytes())["environment"]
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
            if not row.confirmed:
                raise ValueError("Unconfirmed drug")
        out[state] = a.astype(float)
    return keys, tissue, out


@torch.inference_mode()
def run(model, device, check, inspect, wheel):
    prep.active.audit(wheel)
    active_receipts.run(True, None)
    keys, panel, tissue, old, values, hashes = data()
    if model.name != bf.SNAPSHOT:
        raise ValueError("Unexpected model")
    prompts = list(f.f.cf.prompts(panel, f.cd.OUT, model))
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
            v, info = f.infer(net, tok, text, vocab, device)
            y, extra = f.infer(net, tok, text, vocab, device)
            np.testing.assert_array_equal(y, v)
            if info != extra:
                raise ValueError("Different predictions")
            if old_key:
                np.testing.assert_array_equal(v, values[state][old.index(key)])
            stats.append(
                dict(
                    state=tag,
                    key=key,
                    prompt_hash=h,
                    reused=old_key,
                    confirmed=True,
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
    p.add_argument("--wheel", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if a.model and a.wheel:
        run(**vars(a))
    elif a.check and not (a.model or a.wheel or a.inspect):
        frozen()
    else:
        p.error("Supply the pinned model and wheel or --check to replay the archive.")
