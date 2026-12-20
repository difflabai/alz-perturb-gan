"""Use the saved CellGemma generation configuration and retain sampled signed tokens."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import gene_inputs as g
from gene_first import initialize, load, raw_array

CAP = 2048
BATCH = 12
SEEDS = (61, 127, 293)
G = g.OUT / "generated"


def batches(t):
    for state in g.SAMPLED:
        idx = t.index[t.state.eq(state)].to_numpy()
        if len(idx) not in (115, 116):
            raise ValueError("Prompt coverage")
        for j, items in enumerate(np.array_split(idx, (len(idx) + BATCH - 1) // BATCH)):
            for seed in SEEDS:
                # Share the random stream across profile comparisons, never across batches within one profile.
                yield f"{state}-{j}-{seed}", items, seed, j * 100000 + seed


def words(s, truncated, symbols):
    w = s.split()
    if truncated and w and not s[-1].isspace():
        w.pop()
    good = [
        (u[0], u[1:].upper())
        for u in w
        if u[0] in ("+", "-") and u[1:].upper() in symbols
    ]
    plus = {name for sign, name in good if sign == "+"}
    minus = {name for sign, name in good if sign == "-"}
    v = np.zeros(len(symbols), np.int8)
    for changes, offset in ((plus, 1), (minus, -1)):
        for name in changes:
            v[symbols[name]] += offset
    return v, {
        "terms": len(w),
        "valid": len(good),
        "unique": len(plus | minus),
        "both": len(plus & minus),
        "positive": len(plus),
        "negative": len(minus),
    }


def process(tok, t, gene, draws):
    symbols = {v: i for i, v in enumerate(gene)}
    stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    stats = []
    values = []
    for item in draws:
        ids = item["ids"]
        if (
            not (0 < len(ids) <= CAP)
            or set(ids[:-1]) & set(stops)
            or (len(ids) < CAP and ids[-1] not in stops)
        ):
            raise ValueError("Unaccounted stop")
        record = t.loc[item["index"]]
        if record.prompt_hash != item["h"]:
            raise ValueError("Changed prompt")
        stop = ids[-1] in stops
        for cap in (320, CAP):
            r = ids[:cap]
            truncated = r[-1] not in stops
            s = tok.decode(r, skip_special_tokens=True)
            vec, row = words(s, truncated, symbols)
            values.append(vec)
            stats.append(
                dict(
                    **record.to_dict(),
                    index=item["index"],
                    seed=item["seed"],
                    limit=cap,
                    tokens=len(r) - int(not truncated),
                    truncated=truncated,
                    ended=stop,
                    **row,
                )
            )
    z = pd.DataFrame(stats)
    if (
        z.duplicated(["index", "seed", "limit"]).any()
        or len(z) != len(t[t.state.isin(g.SAMPLED)]) * 6
    ):
        raise ValueError("Missing predictions")
    return z, np.stack(values)


def output(tok, t, data, draws, meta, check):
    z, v = process(tok, t, data.gene, draws)
    g.publish(G / "samples.json.gz", draws, check)
    g.publish(G / "stats.csv", z, check)
    if not check:
        np.savez_compressed(G / "signed.npz", value=v)
    if not np.array_equal(v, np.load(G / "signed.npz", allow_pickle=False)["value"]):
        raise ValueError("Different signs")
    g.publish(
        G / "run.json",
        dict(
            **meta,
            stats=g.stamp(G / "stats.csv"),
            samples=g.stamp(G / "samples.json.gz"),
            signs=raw_array(v),
        ),
        check,
    )
    print("Finished", len(draws), len(z), int(z.truncated.sum()), flush=True)


def signature(env):
    return {
        "input": g.stamp(g.OUT / "inputs.json"),
        "model": g.SNAPSHOT,
        "environment": env,
        "code": g.stamp(Path(__file__)),
        "inference": g.stamp(g.HERE / "gene_first.py"),
        "batch": BATCH,
        "cap": CAP,
        "seeds": list(SEEDS),
        "temperature": 0.7,
    }


@torch.inference_mode()
def run(model, folder, device, check):
    data, t, prompts = g.load(model)
    tok, net, env = load(model, device)
    meta = signature(env)
    initialize(folder, meta)
    stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    log = []
    started = time.monotonic()
    for tag, items, seed, batch_seed in batches(t):
        name = folder / (tag + ".json")
        if not name.exists():
            x = tok(
                [prompts[i] for i in items],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(device)
            if x.input_ids.shape[1] + CAP > 16384:
                raise ValueError("Context overflow")
            torch.manual_seed(batch_seed)
            seq = net.generate(
                **x,
                do_sample=True,
                temperature=0.7,
                max_new_tokens=CAP,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stops,
            )
            rows = seq[:, x.input_ids.shape[1] :].tolist()
            draw = []
            for i, ids in zip(items, rows, strict=True):
                cut = next((j + 1 for j, v in enumerate(ids) if v in stops), len(ids))
                if cut < len(ids) and set(ids[cut:]) != {tok.pad_token_id}:
                    raise ValueError("Changed padding")
                draw.append(
                    {
                        "index": int(i),
                        "seed": seed,
                        "h": t.at[i, "prompt_hash"],
                        "ids": ids[:cut],
                    }
                )
            tmp = name.with_suffix(".tmp")
            tmp.write_text(json.dumps(draw, allow_nan=False))
            os.replace(tmp, name)
            print(
                tag,
                len(log) + len(draw),
                max(len(r["ids"]) for r in draw),
                round(torch.cuda.max_memory_allocated(device) / 1e9, 1),
                round(time.monotonic() - started, 1),
                flush=True,
            )
        records = json.loads(name.read_text())
        if [r["index"] for r in records] != items.tolist() or any(
            r["seed"] != seed for r in records
        ):
            raise ValueError("Stale batch")
        log.extend(records)
    output(tok, t, data, log, meta, check)


def frozen():
    r = json.loads((G / "run.json").read_text())
    keys = signature(r["environment"])
    for k, v in keys.items():
        if r[k] != v:
            raise ValueError("Wrong settings")
    t = g.read(G / "stats.csv")
    v = np.load(G / "signed.npz", allow_pickle=False)["value"]
    if (
        r["signs"] != raw_array(v)
        or r["stats"] != g.stamp(G / "stats.csv")
        or r["samples"] != g.stamp(G / "samples.json.gz")
    ):
        raise ValueError("Changed model output")
    return t, v


def replay(model):
    import gzip

    from transformers import AutoTokenizer

    a, t, _ = g.load(model)
    frozen()
    env = json.loads((G / "run.json").read_text())["environment"]
    tok = AutoTokenizer.from_pretrained(
        model, padding_side="left", local_files_only=True
    )
    output(
        tok,
        t,
        a,
        json.loads(gzip.decompress((G / "samples.json.gz").read_bytes())),
        signature(env),
        True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache:
        run(a.snapshot, a.cache, a.device, a.check)
    elif a.check:
        replay(a.snapshot)
    else:
        p.error("Supply --cache or --check")
