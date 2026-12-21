"""Sample complete E4B responses. Archive output IDs rather than a transcription."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import everyday_infer as old
    from context_data import publish
    from everyday_infer import HERE, OUT, bf, cd, cf, mi, read, stamp
require_local(old, bf, cd, cf, mi)
D = cd.D
P = HERE / "full_decoder"
STATES = ("generated", "direct", "projected")
SEEDS = (61, 127, 293)
MAX = 8192
SHORT = 1024
COUNTS = {"copd": 27, "osteo": 4, "alz": 43}
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "decoders/tahoe/config.json",
    "decoders/tahoe/mean_delta_global.json",
    "decoders/tahoe/model.safetensors",
]
FILES = [
    "full_infer.py",
    "FULL_DECODER_PLAN.md",
    "context/profiles.csv.gz",
    "multi/tokens.csv.gz",
    "context_forward.py",
    "../generate.py",
    "everyday/panel.csv",
    "multi/panel.json",
    "multi/prompts.csv",
    "everyday/probabilities.csv.gz",
    "multi/first/run.json",
    "everyday/forecast.json",
    "blood_first.py",
]


def inputs(model):
    if model.name != cd.REVISION or cd.ARM != "v21-mixed":
        raise ValueError("Unexpected inputs")
    mi.verify()
    old.frozen()
    cols = ["key", "name", "smiles", "um", "inchikey"]
    a = read(OUT / "panel.csv")
    b = pd.DataFrame(json.loads((mi.OUT / "panel.json").read_bytes()))
    b["um"] = b.um.astype(float)
    panel = pd.concat([a[cols], b[cols]], ignore_index=True).drop_duplicates(
        ignore_index=True
    )
    if (
        len(panel) != COUNTS[D]
        or not panel.key.is_unique
        or not panel.inchikey.is_unique
        or not panel.um.eq(1).all()
    ):
        raise ValueError("Drug roster")
    records = {}
    for path in [mi.OUT / "prompts.csv", OUT / "probabilities.csv.gz"]:
        for r in read(path).itertuples():
            if r.state not in STATES:
                continue
            if records.setdefault((r.state, r.key), r.prompt_hash) != r.prompt_hash:
                raise ValueError("Prompt disagreement")
    prompts = {}
    for state, key, h, s in cf.prompts(panel, cd.OUT, model):
        if state not in STATES:
            continue
        if h != records[state, key] or h != hashlib.sha256(s.encode()).hexdigest():
            raise ValueError("Prompt changed")
        prompts[state, key] = s
    if set(prompts) != set(records) or len(records) != len(STATES) * (1 + len(panel)):
        raise ValueError("Incomplete prompt set")
    return panel, prompts, records


def manifest(model):
    return {
        "model": cd.REVISION,
        "files": {k: stamp(HERE / k) for k in FILES},
        "weights": {k: stamp(model / k) for k in MODEL_FILES},
    }


def schedule(keys, state, seed, size):
    if (
        size < 1
        or state not in STATES
        or seed not in SEEDS
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Invalid configuration")
    keys = ["blank1", "blank2", *keys]
    r = (STATES.index(state) + 3 * SEEDS.index(seed)) % len(keys)
    order = keys[r:] + keys[:r]
    return [order[j : j + size] for j in range(0, len(order), size)]


def prefix(key):
    return "blank" if key in ("blank1", "blank2") else key


def split(ids, stops, cap=MAX):
    if ids.ndim != 1 or not 0 < len(ids) <= cap or np.min(ids) < 0:
        raise ValueError("Invalid token stream")
    where = np.flatnonzero(np.isin(ids, stops))
    n = int(where[0]) if len(where) else len(ids)
    if n == 0 or not len(where) and n != cap:
        raise ValueError("Empty or unfinished stream")
    return n, not len(where)


def receipt(conf, state, seed, index, rows, hashes, stops):
    return {
        **conf,
        "state": state,
        "seed": seed,
        "batch_seed": seed + 10000 * index,
        "index": index,
        "stops": stops,
        "rows": rows,
        "hashes": [hashes[state, prefix(k)] for k in rows],
    }


def load_batch(dest, meta):
    with np.load(dest, allow_pickle=False) as z:
        data = z["ids"]
        doc = json.loads(z["receipt"].item())
    if (
        doc != meta
        or data.shape[0] != len(meta["rows"])
        or data.ndim != 2
        or data.dtype != np.int32
    ):
        raise ValueError("Different generation request")
    for ids in data:
        split(ids, meta["stops"])
    return data


def save_batch(dest, meta, ids):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez_compressed(out, receipt=json.dumps(meta, sort_keys=True), ids=ids)
    load_batch(tmp, meta)
    tmp.replace(dest)


def configuration(model, env, batch):
    return {
        "source": manifest(model),
        "environment": env,
        "size": batch,
        "limit": MAX,
        "temperature": 0.7,
    }


def per_seed(state, seed, keys, conf, hashes, stops):
    for j, rows in enumerate(schedule(keys, state, seed, conf["size"])):
        meta = receipt(conf, state, seed, j, rows, hashes, stops)
        yield P / "draws" / f"{state}-{seed}-{j:02d}.npz", meta


def frozen(model):
    panel, _prompts, hashes = inputs(model)
    m = json.loads((P / "inference.json").read_bytes())
    conf = m["settings"]
    if conf != configuration(model, conf["environment"], conf["size"]):
        raise ValueError("Sources changed")
    expect = {}
    for state in STATES:
        for seed in SEEDS:
            for dest, meta in per_seed(
                state, seed, list(panel.key), conf, hashes, m["stops"]
            ):
                load_batch(dest, meta)
                expect[dest.name] = stamp(dest)
    if m["files"] != expect or set(expect) != {
        x.name for x in (P / "draws").glob("*.npz")
    }:
        raise ValueError("Inconsistent draws")
    return panel, conf, hashes, m["stops"]


@torch.inference_mode()
def run(model, batch, device, check, inspect):
    if check:
        frozen(model)
        return
    panel, prompts, hashes = inputs(model)
    print(D, len(panel), len(prompts), "unique prompts", flush=True)
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(read(mi.OUT / "tokens.csv.gz"), mi.tokens(tok, model))
    if (
        net.generation_config.top_k != 64
        or net.generation_config.top_p != 0.95
        or tok.padding_side != "left"
    ):
        raise ValueError("Sampling defaults changed")
    conf = configuration(model, env, batch)
    stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    if len(set(stops)) != 2:
        raise ValueError("Unexpected stops")
    (P / "draws").mkdir(parents=True, exist_ok=True)
    files = {}
    for state in STATES:
        for seed in SEEDS:
            for path, meta in per_seed(
                state, seed, list(panel.key), conf, hashes, stops
            ):
                t = time.monotonic()
                if not path.exists():
                    texts = [prompts[state, prefix(k)] for k in meta["rows"]]
                    x = tok(
                        texts,
                        add_special_tokens=False,
                        padding=True,
                        return_tensors="pt",
                    ).to(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.manual_seed(meta["batch_seed"])
                    print(
                        "generating", D, path.name, list(x.input_ids.shape), flush=True
                    )
                    y = net.generate(
                        **x,
                        do_sample=True,
                        temperature=0.7,
                        max_new_tokens=MAX,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=stops,
                        use_cache=True,
                    )
                    ids = y[:, x.input_ids.shape[1] :].cpu().numpy().astype(np.int32)
                    save_batch(path, meta, ids)
                    del y, x
                data = load_batch(path, meta)
                files[path.name] = stamp(path)
                sizes = [split(z, stops)[0] for z in data]
                print(
                    D,
                    path.name,
                    min(sizes),
                    max(sizes),
                    "tokens",
                    round(time.monotonic() - t, 1),
                    "s",
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 1),
                    "GiB",
                    flush=True,
                )
    publish(
        P / "inference.json", {"settings": conf, "stops": stops, "files": files}, False
    )
    frozen(model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    run(**vars(p.parse_args()))
