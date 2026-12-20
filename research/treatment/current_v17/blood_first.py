"""Inference with the frozen CellGemma snapshot before seeing the drug comparison.

Run the same first-signed-gene forecast as gene_first.py in the Alzheimer study.
Reuse identical prompts exactly. Save full probability differences for independent scoring.
"""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import blood_axes as ba
from blood_data import GLOBAL, B, cd, publish
from v17 import HERE

sys.path.insert(0, str(HERE.parent))
from generate import PREAMBLE, ranked

SNAPSHOT = cd.REVISION
FAST = ["+", "-", " +", " -"]
ARCH = B / "inference"
BLANK = "blank"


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
        "model": SNAPSHOT,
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
    for v in FAST:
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


def reference(first, branch, vocab):
    # Independent log-space sum over the four sign paths. Use float64 for
    # normalization over the entire vocabulary, including unselected genes.
    from scipy.special import logsumexp

    ids, signs, _ = vocab
    head = first.double().cpu().numpy()
    tail = branch.double().cpu().numpy()
    log_p = head[signs] - logsumexp(head)
    log_gene = tail[:, ids] - logsumexp(tail, axis=1, keepdims=True)
    joint = np.exp(log_p[:, None] + log_gene)
    return joint[::2].sum(0) - joint[1::2].sum(0), joint.sum()


def infer(net, tok, strg, vocab, device, validate):
    tokens = tok(strg, add_special_tokens=False, return_tensors="pt").to(device)
    signs = torch.tensor(vocab[1], device=device)[:, None]
    inputs = torch.cat([tokens.input_ids.expand(len(signs), -1), signs], 1)
    # Use the two full reference passes separately. The signed branches
    # share no KV cache and we never combine the final two positions.
    first = net(**tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
    branch = net(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
    value, info = paths(first, branch, *vocab)
    info["tokens"] = tokens.input_ids.shape[1]
    u, mass = reference(first, branch, vocab)
    n = np.linalg.norm(value) * np.linalg.norm(u)
    cosine = float(value @ u / n) if n else float(np.array_equal(u, value))
    info["direct_cosine"] = cosine
    info["direct_mass"] = mass
    info["max_signed_error"] = float(abs(value - u).max())
    if (
        cosine < 0.97
        or not np.isfinite(cosine)
        or abs(mass - info["covered"]) > 0.01
        or info["max_signed_error"] > 1e-5
    ):
        raise ValueError((cosine, info))
    if validate:
        # Repeat a full tokenization and both uncached forward passes.
        repeated = tok.encode(strg, add_special_tokens=False, return_tensors="pt")
        if not isinstance(repeated, torch.Tensor):
            repeated = torch.tensor(repeated).reshape(1, -1)
        if not torch.equal(repeated.cpu(), tokens.input_ids.cpu()):
            raise ValueError("Changed tokenizer")
        again = net(**tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        reverse = (
            net(input_ids=inputs.flip(0), use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .flip(0)
        )
        other, check = paths(again, reverse, *vocab)
        np.testing.assert_array_equal(value, other)
        if info["covered"] != check["covered"]:
            raise ValueError("Different repeated forecast")
    return value, info


def text(name, structure, level, src, baseline):
    return (
        f"<bos><|turn>user\n{PREAMBLE}\n\nDrug name: {name}\nDrug SMILES: {structure}\n"
        f"Concentration: {level:g} uM\n\nSource: {src}\n\nMean Global prediction: {baseline}\n"
        "Target: <turn|>\n<|turn>model\n"
    )


def data_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prompts(model):
    profiles = cd.read(B / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    shift = pd.Series(json.loads((model / GLOBAL).read_text())).loc[profiles.index]
    drugs = cd.read(B / "compounds.csv")
    rows = [(r.inchikey, r.drug, r.SMILES, r.level) for r in drugs.itertuples()]
    rows.append((BLANK, "none", "", 0))
    for state in ba.STATES:
        col = profiles[state]
        src = ranked(col)
        baseline = ranked((col + shift).clip(lower=0))
        if len(src.split()) != 1000 or len(baseline.split()) != 1000:
            raise ValueError("Incomplete prompt")
        for key, name, smiles, level in rows:
            s = text(name, smiles, level, src, baseline)
            yield (
                {
                    "state": state,
                    "inchikey": key,
                    "prompt_hash": hashlib.sha256(s.encode()).hexdigest(),
                },
                s,
            )


def meta():
    return {
        k: cd.stamp(HERE / k)
        for k in [
            "blood_first.py",
            "../generate.py",
            "blood/directions.json",
            "blood/inputs.csv.gz",
        ]
    }


def frozen():
    axes = ba.frozen()
    ref = json.loads((B / "forecast.json").read_text())
    if ref["source"] != meta() or ref["stats"] != cd.stamp(B / "probabilities.csv.gz"):
        raise ValueError("Forecast drift")
    manifest = cd.read(B / "inputs.csv.gz")
    compounds = cd.read(B / "compounds.csv")
    values = {}
    for k in ba.STATES:
        with np.load(ARCH / f"{k}.npz", allow_pickle=False) as f:
            v = f["signed"]
        if (
            v.shape != (len(compounds) + 1, len(axes))
            or data_hash(v) != ref["vectors"][k]
        ):
            raise ValueError("Wrong vector data")
        rows = manifest[manifest.state == k].inchikey.tolist()
        if rows != [*compounds.inchikey, BLANK]:
            raise ValueError("Compound order changed")
        values[k] = v.astype(float)
    return axes, compounds, values


@torch.inference_mode()
def run(model, device, check=False):
    axes = ba.frozen()
    if (
        model.name != SNAPSHOT
        or cd.stamp(model / GLOBAL)
        != json.loads((B / "data.json").read_text())["sources"][GLOBAL]
    ):
        raise ValueError("Wrong snapshot")
    items = list(prompts(model))
    manifest = pd.DataFrame([k for k, _ in items])
    publish("inputs.csv.gz", manifest, check)
    tok, net, env = load(model, device)
    vocab = sign_vocab(tok, axes.index, items[0][1])
    seen = {}
    vectors = {}
    stats = []
    if not check:
        ARCH.mkdir(exist_ok=True)
    for state in ba.STATES:
        group = []
        for r, phrase in items:
            if r["state"] != state:
                continue
            key = r["prompt_hash"]
            fresh = key not in seen
            if fresh:
                seen[key] = infer(
                    net,
                    tok,
                    phrase,
                    vocab,
                    device,
                    len(group) == 0 or r["inchikey"] == BLANK,
                )
            values, detail = seen[key]
            stats.append({**r, "new": fresh, **detail})
            if fresh and len(seen) % 10 == 0:
                print(len(seen), "new inputs", flush=True)
            group.append(values)
        mat = np.stack(group)
        if mat.shape != (142, len(axes)) or mat.dtype != np.float32:
            raise ValueError("Missing forecast")
        dest = ARCH / f"{state}.npz"
        if check:
            with np.load(dest, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["signed"], mat)
        else:
            np.savez_compressed(dest, signed=mat)
        vectors[state] = data_hash(mat)
        print(state, len(seen), "unique prompts", flush=True)
    publish("probabilities.csv.gz", pd.DataFrame(stats), check)
    publish(
        "forecast.json",
        {
            "source": meta(),
            "environment": env,
            "sign_tokens": vocab[1],
            "stop": vocab[2],
            "stats": cd.stamp(B / "probabilities.csv.gz"),
            "vectors": vectors,
            "new": len(seen),
            "rows": len(stats),
        },
        check,
    )
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.model, a.device, a.check)
