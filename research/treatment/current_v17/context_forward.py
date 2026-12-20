"""Send each matched context through the frozen CellGemma E4B model."""

import argparse
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import context_data as cd
from context_data import OUT, ROOT, WIDE, D, publish, read, stamp

CODE = Path(os.environ.get("LUNG", ROOT.parents[1])) / "research/treatment"
sys.path[:0] = [str(WIDE), str(CODE / "cell_state"), str(CODE)]
from vectors import WIDTH, prior, unpack
from vectors import features as earlier_features

INDEX = "prompts.csv.gz"
VALUES = "embeddings.npz"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts(v, folder, snapshot):
    from generate import REVISION, batches

    if snapshot.name != REVISION or REVISION != cd.REVISION:
        raise ValueError("Wrong revision")
    panel = [
        {"name": a.name, "smiles": a.smiles, "um": f"{a.um:g}"} for a in v.itertuples()
    ]
    if not v.key.is_unique:
        raise ValueError("Repeated molecule")
    for j, (_, cfg, strings, _) in enumerate(
        batches(folder, snapshot, panel=panel, seeds=(61,))
    ):
        strings = strings[-j:] + strings[:-j] if j else strings
        if strings[-1] != strings[-2] or len(strings) != len(v) + 2:
            raise ValueError("Wrong blank control")
        for i, k in zip([len(v), *range(len(v))], ["blank", *v.key], strict=True):
            s = strings[i]
            if i < len(v):
                item = panel[i]
                head = f"Drug name: {item['name']}\nDrug SMILES: {item['smiles']}\nConcentration: {item['um']} uM"
                if head not in s:
                    raise ValueError("Drug or exposure mismatch")
            yield cfg["profile"], k, digest(s), s


def prompt_table(model, check):
    cd.frozen()
    compounds = read(WIDE / "compounds.csv")
    rows = []
    descriptions = []
    words = {}
    for state, key, h, s in prompts(compounds, OUT, model):
        rows.append({"state": state, "key": key, "prompt_hash": h})
        if key == "blank":
            symbols = (
                s.split("\n\nSource: ")[1]
                .split("\n\nMean Global prediction: ")[0]
                .split()
            )
            if len(set(symbols)) != 1000 or len(symbols) != 1000:
                raise ValueError("Expected top 1000 genes")
            words[state] = symbols
    t = pd.DataFrame(rows)
    if (
        list(words) != list(cd.CONTEXTS)
        or t.duplicated(["state", "key"]).any()
        or len(t) != len(words) * (len(compounds) + 1)
    ):
        raise ValueError("Changed panel")
    for state, a in words.items():
        for other, b in words.items():
            descriptions.append(
                {
                    "state": state,
                    "reference": other,
                    "overlap": len(set(a) & set(b)),
                    "same_position": sum(x == y for x, y in zip(a, b, strict=True)),
                }
            )
    publish(INDEX, t, check)
    publish("input_genes.csv", pd.DataFrame(descriptions), check)
    print(D, len(t), "inputs", t.prompt_hash.nunique(), "distinct", flush=True)
    return compounds, t


def previous_blank(v, model):
    earlier_features()
    table = read(WIDE / INDEX)
    state, key, h, s = next(prompts(v, ROOT / "cell_state", model))
    first = table.iloc[0]
    if (state, key, h) != (first.state, first.key, first.prompt_hash) or key != "blank":
        raise ValueError("Previous blank mismatch")
    old = prior()
    if h not in old:
        raise ValueError("Missing original blank")
    return h, s, old[h]


def audit(t, bits):
    keys = read(WIDE / "compounds.csv").key
    for k in cd.CONTEXTS:
        if t[t.state.eq(k)].key.tolist() != ["blank", *keys]:
            raise ValueError("Changed order")
    if bits.shape != (len(t), 2, WIDTH) or bits.dtype != np.uint16:
        raise ValueError("Changed inference dimensions")
    z = unpack(bits)
    if not np.isfinite(z).all() or (np.linalg.norm(z, axis=-1) <= 0).any():
        raise ValueError("Nonfinite state")
    h = t.prompt_hash.to_numpy(str)
    _, first, ix = np.unique(h, return_index=True, return_inverse=True)
    if not np.array_equal(bits[first[ix]], bits):
        raise ValueError("Inconsistent repeated prompt")
    pre = z[:, 0].reshape(len(cd.CONTEXTS), -1, WIDTH).astype(float)
    pre /= np.linalg.norm(pre, axis=-1, keepdims=True)
    agree = (pre * pre[:1]).sum(-1)
    if agree.min() < 0.999:
        raise ValueError("Drug prefix depends on cell state")
    return {
        "bits_sha256": hashlib.sha256(bits.astype("<u2").tobytes()).hexdigest(),
        "prefix_min_cosine": float(agree.min()),
        "prefix_exact": int(np.all(pre[:1] == pre, axis=(0, 2)).sum()),
        "rows": len(t),
        "unique": len(first),
        "prompts": stamp(OUT / INDEX),
        "profiles": stamp(OUT / "profiles.json"),
        "implementation": stamp(cd.HERE / "context_forward.py"),
    }


def expected():
    rec = json.loads((ROOT / "mechanisms" / "inference.json").read_text())["model"]
    if rec["revision"] != cd.REVISION:
        raise ValueError("Model revision")
    return rec


def frozen():
    cd.frozen()
    f = json.loads((OUT / "inference.json").read_text())
    t = read(OUT / INDEX)
    with np.load(OUT / VALUES, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["index"], t.prompt_hash.to_numpy(str))
        bits = data["states"]
    if (
        f["model"] != expected()
        or f["verification"] != audit(t, bits)
        or not f["blank_replayed"]
    ):
        raise ValueError("Changed model or embeddings")
    return t, bits


def store(t, rows, model, h, check):
    data = np.stack(rows)
    dest = OUT / VALUES
    receipt = {
        "model": model,
        "blank_replayed": True,
        "blank_hash": h,
        "verification": audit(t, data),
    }
    if not check:
        np.savez_compressed(dest, index=t.prompt_hash.to_numpy(str), states=data)
    publish("inference.json", receipt, check)
    frozen()


def infer(model, cache, device, check):
    import study
    import torch
    from encode import emit, save_row
    from transformers import AutoModelForCausalLM

    table, t = prompt_table(model, True)
    first, blank, old = previous_blank(table, model)
    if cache.resolve().is_relative_to(cd.HERE.parents[2]):
        raise ValueError("Cache outside git required")
    cache.mkdir(exist_ok=True, parents=True)
    net = AutoModelForCausalLM.from_pretrained(
        model, device_map={"": device}, dtype=torch.bfloat16
    ).eval()
    env = {
        "revision": model.name,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "attention": net.config._attn_implementation,
        "hardware": torch.cuda.get_device_name(device),
        "precision": "bfloat16",
        "positions": ["pre_source", "last"],
        "batch": 1,
    }
    if env != expected() or net.config.hidden_size != WIDTH:
        raise ValueError("Unexpected environment")
    config = cache / "manifest.json"
    receipt = {
        **env,
        "script": stamp(cd.HERE / "context_forward.py"),
        "inputs": stamp(OUT / INDEX),
    }
    if config.exists() and json.loads(config.read_text()) != receipt:
        raise ValueError("Mismatched cache")
    config.write_text(json.dumps(receipt, sort_keys=True))
    start = time.monotonic()
    with torch.inference_mode(), patch.object(study, "snapshot", return_value=model):

        def new(h, s):
            return emit(net.model, device, study.encoded({h: s})[h])

        test = new(first, blank)
        if not np.array_equal(test, old):
            raise ValueError("Archived blank does not reproduce")
        print(D, "archived blank reproduced", flush=True)
        results = []
        for i, ((state, key, h, s), r) in enumerate(
            zip(prompts(table, OUT, model), t.itertuples(), strict=True)
        ):
            if (state, key, h) != (r.state, r.key, r.prompt_hash):
                raise ValueError("Changed prompt")
            f = cache / (h + ".npy")
            if not f.exists():
                val = new(h, s)
                if (
                    val.shape != (2, WIDTH)
                    or val.dtype != np.uint16
                    or not np.isfinite(unpack(val)).all()
                ):
                    raise ValueError("Unexpected representation")
                save_row(cache, h, val)
            results.append(np.load(f, allow_pickle=False))
            if i % 100 == 0:
                print(
                    D,
                    i + 1,
                    len(t),
                    state,
                    round(time.monotonic() - start, 2),
                    "seconds",
                    flush=True,
                )
        store(t, results, env, first, check)
        print(D, len(results), "states complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache:
        infer(a.snapshot, a.cache, a.device, a.check)
    else:
        v, _ = prompt_table(a.snapshot, a.check)
        previous_blank(v, a.snapshot)
        if a.check and (OUT / "inference.json").exists():
            frozen()
