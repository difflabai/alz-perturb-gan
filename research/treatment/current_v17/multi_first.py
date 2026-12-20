"""Read first signed-gene probabilities, with shared prefix and an uncached check."""

import argparse
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import multi_inputs as g

OUT = g.OUT
WARE = OUT / "first"


def load(model, device):
    tok = AutoTokenizer.from_pretrained(
        model, padding_side="left", local_files_only=True
    )
    net = AutoModelForCausalLM.from_pretrained(
        model, device_map={"": device}, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    env = {
        "precision": "bfloat16",
        "model": model.name,
        "torch": str(torch.__version__),
        "attention": net.config._attn_implementation,
        "transformers": version("transformers"),
        "hardware": torch.cuda.get_device_name(device),
    }
    if env != {
        "precision": "bfloat16",
        "model": g.SNAPSHOT,
        "torch": "2.14.1+cu130",
        "attention": "sdpa",
        "transformers": "5.25.1",
        "hardware": "NVIDIA RTX A6000",
    }:
        raise ValueError(env)
    return tok, net, env


def sign_vocab(tok, genes, example):
    ids = tok.convert_tokens_to_ids(list(genes))
    prefix = tok.encode(example, add_special_tokens=False)
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    if len(set(ids)) != len(genes) or tok.convert_ids_to_tokens(ids) != list(genes):
        raise ValueError("Ambiguous tokens")
    signs = []
    for v in g.FAST:
        [j] = tok.encode(v, add_special_tokens=False)
        if tok.encode(example + v, add_special_tokens=False) != [*prefix, j]:
            raise ValueError("Sign was merged")
        signs.append(j)
        words = tok.batch_decode([[j, i] for i in ids], skip_special_tokens=False)
        if words != [v + h for h in genes]:
            raise ValueError("Unexpected gene decoding")
    if len({*ids, *stop, *signs}) != len(genes) + 6:
        raise ValueError("Nonunique vocabulary")
    return ids, signs, stop


def paths(head, tail, genes, signs, stop):
    first = torch.softmax(head.float(), -1).double().cpu()
    second = torch.softmax(tail.float(), -1).double().cpu()
    signed = first[signs, None] * second[:, genes]
    mass = signed.sum(1).numpy()
    value = (signed[0] + signed[2] - signed[1] - signed[3]).numpy().astype("float32")
    p = first[signs].numpy()
    end = first[stop].sum().item()
    if (
        not np.isfinite(value).all()
        or mass.sum() > p.sum() + 1e-6
        or end + p.sum() > 1.00001
    ):
        raise ValueError("Invalid probability mass")
    return value, {
        "positive": mass[0] + mass[2],
        "negative": mass[1] + mass[3],
        "initial_sign": p.sum(),
        "stop": end,
        "space": p[2:].sum(),
        "covered": mass.sum(),
        "l1": np.abs(value.astype(float)).sum(),
    }


def infer(net, tok, strg, vocab, device, validate):
    tokens = tok(strg, add_special_tokens=False, return_tensors="pt").to(device)
    out = net(**tokens, use_cache=True, logits_to_keep=1)
    first = out.logits[0, -1]
    signs = torch.tensor(vocab[1], device=device)[:, None]
    past = out.cache
    past.batch_repeat_interleave(len(signs))
    branch = net(input_ids=signs, cache=past, use_cache=True, logits_to_keep=1).logits[
        :, -1
    ]
    v, info = paths(first, branch, *vocab)
    info["tokens"] = tokens.input_ids.shape[1]
    if validate:
        inputs = torch.cat([tokens.input_ids.expand(len(signs), -1), signs], 1)
        raw = net(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
        u, other = paths(first, raw, *vocab)
        n = np.linalg.norm(v) * np.linalg.norm(u)
        cosine = float(v @ u / n) if n else float(np.array_equal(u, v))
        info["direct_cosine"] = cosine
        info["direct_mass"] = other["covered"]
        if (
            cosine < 0.97
            or not np.isfinite(cosine)
            or abs(other["covered"] - info["covered"]) > 0.01
        ):
            raise ValueError((cosine, info))
    return v, info


def initialize(folder, settings):
    if folder.resolve().is_relative_to(g.HERE.parents[2]):
        raise ValueError("Use a separate cache")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f = folder / "info.json"
    if f.exists():
        if json.loads(f.read_text()) != settings:
            raise ValueError("Stale cache")
    else:
        if any(folder.iterdir()):
            raise ValueError("Missing settings")
        f.write_text(json.dumps(settings, sort_keys=True) + "\n")


def raw_array(x):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def frozen():
    ref = json.loads((WARE / "run.json").read_text())
    if (
        ref["input"] != g.stamp(OUT / "prompts.json")
        or ref["code"] != g.stamp(Path(__file__))
        or ref["stats"] != g.stamp(WARE / "stats.csv")
    ):
        raise ValueError("Changed forecasts")
    x = g.read(OUT / "prompts.csv")
    values = {}
    for name in g.STATES:
        v = np.load(WARE / (name + ".npz"), allow_pickle=False)["signed"]
        if raw_array(v) != ref["arrays"][name] or v.shape != (
            x.state.eq(name).sum(),
            len(g.read(OUT / "tokens.csv.gz")),
        ):
            raise ValueError("Rows changed")
        values[name] = v
    return values


@torch.inference_mode()
def run(model, folder, device, check):
    data, t, strings = g.load(model)
    tok, net, env = load(model, device)
    vocab = sign_vocab(tok, data.gene, strings[0])
    receipt = {
        "input": g.stamp(OUT / "prompts.json"),
        "code": g.stamp(Path(__file__)),
        "environment": env,
        "sign_ids": vocab[1],
        "stop_ids": vocab[2],
    }
    initialize(folder, receipt)
    begin = time.monotonic()
    print("Started", env, vocab[1], flush=True)
    stats = []
    values = {k: [] for k in g.STATES}
    for i, rec in t.iterrows():
        h = rec.prompt_hash
        path = folder / (h + ".npz")
        compare = len(values[rec.state]) < 2 or rec.key == "blank"
        if not path.exists():
            v, q = infer(net, tok, strings[i], vocab, device, compare)
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.savez(f, x=v, meta=json.dumps({"h": h, "q": q}))
            os.replace(tmp, path)
        with np.load(path, allow_pickle=False) as stored:
            v = stored["x"]
            q = json.loads(str(stored["meta"]))
        if (
            v.shape != (len(data),)
            or q["h"] != h
            or not np.isfinite(v).all()
            or compare != ("direct_cosine" in q["q"])
        ):
            raise ValueError("Damaged array")
        values[rec.state].append(v)
        stats.append(dict(**rec.to_dict(), **q["q"]))
        if i % 100 == 0 or i == 2:
            print(
                i,
                rec.state,
                q["q"].get("direct_cosine"),
                f"{q['q']['covered']:.6g}",
                round(time.monotonic() - begin, 2),
                flush=True,
            )
    g.publish(WARE / "stats.csv", pd.DataFrame(stats), check)
    receipt["stats"] = g.stamp(WARE / "stats.csv")
    receipt["arrays"] = {}
    for k in g.STATES:
        v = np.vstack(values[k])
        receipt["arrays"][k] = raw_array(v)
        if not check:
            np.savez_compressed(WARE / (k + ".npz"), signed=v)
    g.publish(WARE / "run.json", receipt, check)
    frozen()
    print("Saved", len(stats), "row predictions", flush=True)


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
        g.load(a.snapshot)
        print("Checked", sum(map(len, frozen().values())), "rows")
    else:
        p.error("Supply --cache or --check")
