"""Predict each unique exposure twice and verify the archived parent and blank exactly."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import active_receipts
    import resveratrol_panel as panel
    from resveratrol_panel import (
        CHECKS,
        HERE,
        SET,
        STATES,
        P,
        active,
        bf,
        f,
        inf,
        publish,
        read,
    )
require_local(panel, inf, active, f, bf, active_receipts)
FILES = [
    SET,
    inf.RECEIPT,
    HERE / "resveratrol_infer.py",
    HERE / "synapse_infer.py",
    HERE / "second_gene.py",
    HERE / "blood_first.py",
    HERE / "active_receipts.py",
]
RECEIPT = P / "predictions.json"


def metadata(keys, env, digests):
    return {
        "keys": keys,
        "digests": digests,
        "environment": env,
        "files": inf.fingerprints([*FILES, P / "diagnostics.csv"]),
        "runs_per_prompt": 2,
    }


def base():
    x = panel.frozen()
    old, tissue, v = inf.frozen()
    previous = {
        k: {
            s: m[old.index("CHEMBL165" if k != "blank" else "blank")].astype(np.float32)
            for s, m in v.items()
        }
        for k in CHECKS
    }
    return x, ["blank", *x.key], tissue, previous


def validate(state, keys, tissue, previous, v, stats):
    f.verify(v, stats, keys, tissue)
    for k in CHECKS:
        np.testing.assert_array_equal(v[keys.index(k)], previous[k][state])
    if not stats.state.eq(state).all() or (stats.prompt_hash.str.len() != 64).any():
        raise ValueError("Invalid state or hash")
    return bf.data_hash(v)


def frozen():
    x, keys, tissue, previous = base()
    stats = read(P / "diagnostics.csv")
    if (
        len(stats) != 244
        or stats.prompt_hash.nunique() != 244
        or set(stats.state) != set(STATES)
    ):
        raise ValueError("Missing prompts")
    env = inf.original()
    out = {}
    digests = {}
    for s in STATES:
        with np.load(P / (s + ".npz"), allow_pickle=False) as data:
            v = data["vectors"]
        digests[s] = validate(s, keys, tissue, previous, v, stats[stats.state.eq(s)])
        out[s] = v.astype(float)
    if json.loads(RECEIPT.read_text()) != metadata(keys, env, digests):
        raise ValueError("Prediction receipt differs")
    return x, keys, tissue, out


@torch.inference_mode()
def run(model, device, wheel, cache, check, inspect):
    active.audit(wheel)
    active_receipts.run(True, None)
    x, keys, tissue, previous = base()
    prompts = panel.prompt_table(model, x)
    if inspect:
        print(len(prompts), "unique prompts", len(keys), "per context")
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, inf.mi.tokens(tok, model))
    if env != inf.original():
        raise ValueError("Changed environment")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        file = cache / "receipt.json"
        if check or (not file.exists() and any(cache.iterdir())):
            raise ValueError("Use a private resumption cache for fresh runs only")
        publish(
            file.resolve(),
            {
                "files": inf.fingerprints(FILES),
                "environment": env,
                "hashes": [h for _, _, h, _ in prompts],
            },
            file.exists(),
        )
    stats = []
    digests = {}
    for state in STATES:
        batch = [a for a in prompts if a[0] == state]
        vocab = bf.sign_vocab(tok, tissue.gene.tolist(), batch[0][3])
        vectors = []
        for i, (_, k, h, t) in enumerate(batch):
            v, info = inf.predict_twice(net, tok, t, vocab, device, cache, h)
            if k in previous:
                np.testing.assert_array_equal(v, previous[k][state])
            stats.append(dict(state=state, key=k, prompt_hash=h, **info))
            vectors.append(v)
            if i % 4 == 0 or i == len(batch) - 1:
                print(
                    state,
                    i,
                    k,
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                    "GiB",
                    flush=True,
                )
        values = np.stack(vectors)
        digests[state] = validate(
            state, keys, tissue, previous, values, pd.DataFrame(stats[-len(batch) :])
        )
        dest = P / (state + ".npz")
        if check:
            with np.load(dest, allow_pickle=False) as z:
                np.testing.assert_array_equal(values, z["vectors"])
        else:
            np.savez_compressed(dest, vectors=values)
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    publish(RECEIPT, metadata(keys, env, digests), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--inspect", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.model and args.wheel:
        run(**vars(args))
    elif args.check and not (args.cache or args.inspect or args.model or args.wheel):
        frozen()
    else:
        cli.error(
            "Provide a local CellGemma snapshot and wheel, or --check to verify cached predictions"
        )
