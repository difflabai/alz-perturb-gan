"""Predict each compound twice, using the locked Alzheimer tissue prompts and blanks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import synapse_panel as prep
    from second_gene import STATES, bf, mi
    from synapse_panel import HERE, P, f, publish, read, stamp
require_local(prep, f, bf, mi)
PRIOR = "15189b7210e241e2bd19ca606d678cb4b4519399"
FILES = [
    P / "panel.json",
    f.P / "receipts.json",
    HERE / "synapse_infer.py",
    HERE / "second_gene.py",
    HERE / "context_forward.py",
    HERE / "blood_first.py",
]
RECEIPT = P / "predictions.json"


def base():
    panel = prep.frozen()[1]
    old, tissue, v = f.frozen()
    oldhash = (
        read(f.P / "diagnostics.csv")
        .set_index(["state", "key"], verify_integrity=True)
        .prompt_hash.to_dict()
    )
    keys = ["blank", *panel.key]
    if len(keys) != 103 or len(set(keys) & set(old)) != 6:
        raise ValueError("Coverage")
    return keys, panel, tissue, old, v, oldhash


def fingerprints(paths):
    return {str(x.relative_to(HERE)): stamp(x) for x in paths}


def original():
    return json.loads((f.P / "receipts.json").read_text())["environment"]


def inputs(model, panel, keys, old, hashes):
    if model.name != bf.SNAPSHOT:
        raise ValueError("Unexpected model")
    prompts = list(f.f.cf.prompts(panel, f.cd.OUT, model))
    if [(s, k) for s, k, h, t in prompts] != [
        (s, k) for s in STATES for k in keys
    ] or len({h for s, k, h, t in prompts}) != len(prompts):
        raise ValueError("Prompt set changed")
    if any(h != hashes[s, k] for s, k, h, t in prompts if k in old):
        raise ValueError("Original prompts changed")
    print(len(prompts), "prompts", sum(k not in old for s, k, h, t in prompts), "new")
    return prompts


def frozen():
    keys, _, tissue, old, values, hashes = base()
    receipt = json.loads(RECEIPT.read_bytes())
    stats = read(P / "diagnostics.csv")
    if (
        receipt["files"] != fingerprints([*FILES, P / "diagnostics.csv"])
        or receipt["panel"] != PRIOR
        or receipt["environment"] != original()
        or receipt["keys"] != keys
        or len(stats) != stats.prompt_hash.nunique()
        or len(stats) != len(keys) * 4
    ):
        raise ValueError("Missing predictions")
    out = {}
    for state in STATES:
        table = stats[stats.state.eq(state)]
        with np.load(P / (state + ".npz"), allow_pickle=False) as z:
            x = z["vectors"]
        f.verify(x, table, keys, tissue)
        if receipt["digests"][state] != bf.data_hash(x):
            raise ValueError("Changed values")
        for i, r in enumerate(table.itertuples()):
            if r.reused != (r.key in old) or r.confirmed != (
                not r.reused or r.key == "blank"
            ):
                raise ValueError("Mismatched replay")
            if r.reused:
                if r.prompt_hash != hashes[state, r.key]:
                    raise ValueError("Inconsistent prompts")
                np.testing.assert_array_equal(x[i], values[state][old.index(r.key)])
        out[state] = x.astype(float)
    return keys, tissue, out


def predict_twice(net, tok, text, vocab, device, folder, digest):
    dest = folder / (digest + ".npz") if folder else None
    if dest and dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            item = z["vec"]
            stats = json.loads(z["stats"].item())
            if z["digest"].item() != bf.data_hash(item) or z["text"].item() != digest:
                raise ValueError("Changed local cache")
            return item, stats
    y, stats = f.infer(net, tok, text, vocab, device)
    again, other = f.infer(net, tok, text, vocab, device)
    np.testing.assert_array_equal(y, again)
    if stats != other:
        raise ValueError("Inconsistent repeated prediction")
    if dest:
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            vec=y,
            stats=json.dumps(stats, sort_keys=True, allow_nan=False),
            digest=bf.data_hash(y),
            text=digest,
        )
        tmp.replace(dest)
    return y, stats


@torch.inference_mode()
def run(model, device, cache, check, inspect):
    keys, panel, tissue, old, values, hashes = base()
    prompts = inputs(model, panel, keys, old, hashes)
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    if env != original():
        raise ValueError("Changed environment")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        file = cache / "receipt.json"
        if check or (not file.exists() and any(cache.iterdir())):
            raise ValueError("Use an empty private folder for resumption")
        publish(
            file.resolve(),
            {
                "files": fingerprints(FILES),
                "environment": env,
                "hashes": [h for _, _, h, _ in prompts],
            },
            file.exists(),
        )
    stats = []
    digests = {}
    for state in STATES:
        batch = [r for r in prompts if r[0] == state]
        vocab = bf.sign_vocab(tok, tissue.gene.tolist(), batch[0][3])
        vectors = []
        for i, (s, k, h, t) in enumerate(batch):
            previous = k in old
            fresh = not previous or k == "blank"
            info = {}
            if previous:
                v = values[s][old.index(k)].astype(np.float32)
            if fresh:
                y, info = predict_twice(
                    net, tok, t, vocab, device, None if previous else cache, h
                )
                if previous:
                    np.testing.assert_array_equal(y, v)
                v = y
            stats.append(
                dict(
                    state=s,
                    key=k,
                    prompt_hash=h,
                    reused=previous,
                    confirmed=fresh,
                    **info,
                )
            )
            vectors.append(v)
            if i % 5 == 0 or i == len(batch) - 1:
                print(
                    state,
                    i,
                    k,
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                    "GiB",
                    flush=True,
                )
        x = np.stack(vectors)
        f.verify(x, pd.DataFrame(stats[-len(batch) :]), keys, tissue)
        dest = P / (state + ".npz")
        if check:
            with np.load(dest, allow_pickle=False) as z:
                np.testing.assert_array_equal(x, z["vectors"])
        else:
            np.savez_compressed(dest, vectors=x)
        digests[state] = bf.data_hash(x)
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    publish(
        RECEIPT,
        {
            "panel": PRIOR,
            "files": fingerprints([*FILES, P / "diagnostics.csv"]),
            "keys": keys,
            "digests": digests,
            "environment": env,
        },
        check,
    )
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--inspect", action="store_true")
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    if args.model:
        run(**vars(args))
    elif args.check and not (args.cache or args.inspect):
        frozen()
    else:
        cli.error("Provide a local CellGemma snapshot or --check")
