"""Isolate spelling changes in CellGemma and require exact reproducibility."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import notation_panel as prep
    from notation_panel import (
        HERE,
        P,
        active,
        active_receipts,
        bf,
        f,
        mi,
        publish,
        read,
        stamp,
    )
require_local(f, bf, mi, active, active_receipts, prep)
RECEIPT = P / "predictions.json"
FILES = [prep.INPUT, HERE / "notation_infer.py"]
STATES = f.STATES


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


def fingerprints(files):
    return {str(p.relative_to(HERE)): stamp(p) for p in files}


def metadata(keys, env, digests):
    return {
        "keys": keys,
        "environment": env,
        "digests": digests,
        "files": fingerprints([*FILES, P / "diagnostics.csv"]),
        "runs_per_prompt": 2,
    }


def original():
    return json.loads((f.P / "receipts.json").read_bytes())["environment"]


def base():
    x = prep.frozen()
    parents, tissue, values = f.frozen()
    variants = x[~x.duplicated(["parent", "smiles"]) & ~x.version.eq("original")]
    keys = ["blank", *(variants.parent + "_" + variants.version)]
    if ["blank", *x.parent.unique()] != parents:
        raise ValueError("Missing parent")
    return x, keys, tissue, values


def validate(s, keys, tissue, old, v, stats):
    f.verify(v, stats, keys, tissue)
    log = read(P / "prompts.csv")
    sel = log[log.state.eq(s) & ~log.key.str.endswith("_original")]
    if not stats.state.eq(s).all() or list(stats.prompt_hash) != list(sel.prompt_hash):
        raise ValueError("Unexpected input")
    np.testing.assert_array_equal(v[0], old[s][0])
    return bf.data_hash(v)


def frozen():
    x, keys, tissue, values = base()
    stats = read(P / "diagnostics.csv")
    if (
        len(stats) != len(keys) * 4
        or stats.prompt_hash.nunique() != len(stats)
        or set(stats.state) != set(STATES)
    ):
        raise ValueError("Missing prompts")
    out = {}
    digests = {}
    for s in STATES:
        with np.load(P / (s + ".npz"), allow_pickle=False) as data:
            v = data["vectors"]
        digests[s] = validate(s, keys, tissue, values, v, stats[stats.state.eq(s)])
        out[s] = v.astype(float)
    if json.loads(RECEIPT.read_text()) != metadata(keys, original(), digests):
        raise ValueError("Prediction receipt differs")
    return x, keys, tissue, values, out


@torch.inference_mode()
def run(model, device, wheel, cache, check, inspect):
    active.audit(wheel)
    active_receipts.run(True, None)
    x, keys, tissue, previous = base()
    prompts, log = prep.prompts(model, x, prep.vocab(model))
    publish(P / "prompts.csv", log, True)
    if inspect:
        print(len(prompts), "unique prompts", len(keys), "per context")
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    if env != original():
        raise ValueError("Changed environment")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        file = cache / "receipt.json"
        if check or (not file.exists() and any(cache.iterdir())):
            raise ValueError("Use a private resumption cache for fresh runs only")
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
    for state in ("generated", "direct", "projected", "reference"):
        batch = [a for a in prompts if a[0] == state]
        vocab = bf.sign_vocab(tok, tissue.gene.tolist(), batch[0][3])
        vectors = []
        for i, (_, k, h, t) in enumerate(batch):
            v, info = predict_twice(net, tok, t, vocab, device, cache, h)
            if k == "blank":
                np.testing.assert_array_equal(v, previous[state][0])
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
