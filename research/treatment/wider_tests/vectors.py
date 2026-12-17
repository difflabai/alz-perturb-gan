"""Read exact prompts once. Reuse identical CellGemma outputs, infer missing prompts."""

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from roster import CODE, HERE, ROOT, D, emit, read, stamp

PROFILES = ("reference", "direct", "separate")
REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
WIDTH = 2560


def prompts(v):
    sys.path[:0] = [str(CODE / "cell_state"), str(CODE)]
    from generate import REVISION, batches
    from study import digest, snapshot

    if REVISION != REV:
        raise ValueError("Model revision")
    # A name may be shared by different compounds. Preserve the chemical key,
    # map each model prompt by its position before rotating the blank controls.
    panel = [
        {"name": a.name, "smiles": a.smiles, "um": f"{a.um:g}"} for a in v.itertuples()
    ]
    keys = list(v.key) + ["blank", "blank2"]
    seen = set()
    for j, (_, cfg, strings, _) in enumerate(
        batches(ROOT / "cell_state", snapshot(), panel=panel, seeds=(61,))
    ):
        state = cfg["profile"]
        if state not in PROFILES:
            continue
        if state in seen:
            raise ValueError("Duplicate state")
        seen.add(state)
        # The generator rotates the order by the profile index for seed 61.
        strings = strings[-j:] + strings[:-j] if j else strings
        if strings[-1] != strings[-2]:
            raise ValueError("Blank mismatch")
        for i in [len(v), *range(len(v))]:
            s = strings[i]
            if i < len(v):
                item = panel[i]
                head = f"Drug name: {item['name']}\nDrug SMILES: {item['smiles']}\nConcentration: {item['um']} uM"
                if head not in s:
                    raise ValueError("Prompt mismatch")
            yield state, keys[i], digest(s), s
    if seen != set(PROFILES):
        raise ValueError("Missing state")


def unpack(bits):
    if bits.dtype != np.uint16:
        raise ValueError("Expected raw bfloat16")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def validate(a, index):
    if a.shape != (len(index), 2, WIDTH) or a.dtype != np.uint16:
        raise ValueError("Corrupted code")
    values = unpack(a)
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=-1) == 0):
        raise ValueError("Invalid vector")
    p = values[:, 0].reshape(3, -1, WIDTH).astype(float)
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    sim = (p * p[[0]]).sum(-1)
    if sim.min() < 0.999:
        raise ValueError("Drug prefix depends on the cell input")
    return {
        "exact_prefixes": int(np.all(p == p[[0]], axis=(0, 2)).sum()),
        "min_prefix_cosine": float(sim.min()),
        "values": hashlib.sha256(a.tobytes()).hexdigest(),
        "index": hashlib.sha256("\n".join(index).encode()).hexdigest(),
    }


def prior():
    base = ROOT / "cell_state"
    old = json.loads((base / "run.json").read_text())
    if old["revision"] != REV:
        raise ValueError("Changed version")
    with np.load(base / "representations.npz") as z:
        a = z["states"]
        h = z["index"].astype(str)
    if (
        list(h) != read(base / "prompts.csv").prompt_hash.tolist()
        or hashlib.sha256(a.tobytes()).hexdigest() != old["bfloat16_sha256"]
    ):
        raise ValueError("Vector hash")
    return dict(zip(h, a, strict=True))


def acquire(cache, device, check=False):
    import torch
    from encode import emit as forward
    from encode import save_row
    from study import encoded, snapshot
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(1)
    v = read(HERE / "compounds.csv")
    old = prior()
    net = None
    values = []
    audit = []
    cache.mkdir(parents=True, exist_ok=True)
    release = json.loads((ROOT / "repurpose/freeze.json").read_text())
    if release["release"] != "0.18.1" or release["recipe"] != "unified_v17":
        raise ValueError("Unexpected cell model")
    meta = {
        "revision": REV,
        "precision": "bfloat16",
        "batch": 1,
        "inputs": stamp(ROOT / "cell_state/profiles.csv.gz"),
        "compounds": stamp(HERE / "compounds.csv"),
        "particlegan": release["release"],
        "recipe": release["recipe"],
    }
    start = time.monotonic()
    n_new = 0
    prev = None
    for state, key, h, s in prompts(v):
        saved = cache / (h + ".npy")
        if h in old:
            val = old[h]
        else:
            if net is None:
                net = AutoModelForCausalLM.from_pretrained(
                    snapshot(), device_map={"": device}, dtype=torch.bfloat16
                ).eval()
                if net.config.hidden_size != WIDTH:
                    raise ValueError("Width")
                meta.update(
                    torch=str(torch.__version__),
                    transformers=version("transformers"),
                    cuda=torch.version.cuda,
                    attention=net.config._attn_implementation,
                    gpu=torch.cuda.get_device_name(device),
                )
                manifest = cache / "manifest.json"
                content = json.dumps(meta, sort_keys=True)
                if manifest.exists() and content != manifest.read_text():
                    raise ValueError("Cache provenance")
                manifest.write_text(content)
                if prev is None:
                    raise ValueError("Missing blank for calibration")
                # Check the same device and inference path against an archived blank.
                blank, prompt = prev
                with torch.inference_mode():
                    replay = forward(net.model, device, encoded({blank: prompt})[blank])
                if not np.array_equal(replay, old[blank]):
                    raise ValueError("Archived blank does not replay")
            if not saved.exists():
                with torch.inference_mode():
                    val = forward(net.model, device, encoded({h: s})[h])
                if val.shape != (2, WIDTH) or not np.isfinite(unpack(val)).all():
                    raise ValueError("Invalid output")
                save_row(cache, h, val)
            else:
                val = np.load(saved)
            n_new += 1
            if n_new % 100 == 0 or n_new == 1:
                print(
                    D, state, n_new, round(time.monotonic() - start, 1), "s", flush=True
                )
        if key == "blank":
            if h not in old:
                raise ValueError("Unknown blank")
            prev = (h, s)
        values.append(val)
        audit.append({"state": state, "key": key, "prompt_hash": h, "reused": h in old})
    t = pd.DataFrame(audit)
    bits = np.stack(values)
    index = t.prompt_hash.to_numpy(dtype=str)
    meta.update(validate(bits, index))
    meta.update(new=n_new, reused=len(t) - n_new)
    emit("prompts.csv.gz", t, check)
    if n_new:
        p = HERE / "embeddings.npz"
        if not check:
            np.savez_compressed(p, index=index, states=bits)
        with np.load(p) as z:
            np.testing.assert_array_equal(z["index"], index)
            np.testing.assert_array_equal(z["states"], bits)
    emit("inference.json", meta, check)
    print(D, meta, flush=True)


def features():
    v = read(HERE / "compounds.csv")
    t = read(HERE / "prompts.csv.gz")
    meta = json.loads((HERE / "inference.json").read_text())
    if meta["compounds"] != stamp(HERE / "compounds.csv") or meta["inputs"] != stamp(
        ROOT / "cell_state/profiles.csv.gz"
    ):
        raise ValueError("Changed prompts")
    index = t.prompt_hash.to_numpy(dtype=str)
    if meta["new"]:
        with np.load(HERE / "embeddings.npz") as z:
            np.testing.assert_array_equal(z["index"], index)
            bits = z["states"]
    else:
        old = prior()
        bits = np.stack([old[h] for h in index])
    if not all(meta[k] == x for k, x in validate(bits, index).items()):
        raise ValueError("Changed vectors")
    y = {}
    for state in PROFILES:
        r = t[t.state == state]
        if r.key.tolist() != ["blank", *v.key.tolist()]:
            raise ValueError("Prompt order")
        q = unpack(bits[r.index]).astype(float)
        if state == "reference":
            prefix = q[1:, 0] - q[0, 0]
        y[state] = q[1:, 1] - q[0, 1]
    return {
        "prefix": prefix,
        "measured": y["direct"] - y["reference"],
        "generated": y["separate"] - y["reference"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache:
        sys.path[:0] = [str(CODE / "cell_state"), str(CODE)]
        acquire(a.cache / D, a.device, a.check)
    print(D, {k: x.shape for k, x in features().items()})
