"""CellGemma E4B at identical drug descriptors across tissue profiles. No outcome inputs."""

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from transformers.integrations import hub_kernels as _hf_kernels  # noqa: F401

import context_forward as cf
import three_base as base
from three_base import HERE, D, L, P, save, stamp, table

STATES = cf.cd.CONTEXTS
G = P / "cell"
AMOUNTS = (5.0, 2.5) if D == "osteo" else (5.0,)
INDEX = G / "prompts.csv.gz"


def requests(v, model):
    for amount in AMOUNTS:
        for label, k, h, txt in cf.prompts(v.assign(um=amount), cf.OUT, model):
            yield label, k, amount, h, txt


def archive():
    t, bits = cf.frozen()
    archive = dict(zip(t.prompt_hash, bits, strict=True))
    if D == "osteo":
        import osteoblast_forward as ob

        _, q, u = ob.stored()
        for h, item in zip(q.prompt_hash, u, strict=True):
            if h in archive:
                np.testing.assert_array_equal(archive[h], item)
            archive[h] = item
    return archive


def inputs(model, check):
    v = base.frozen()
    old = archive()
    rows = []
    config = json.loads((cf.OUT / "profiles.json").read_text())
    if (
        config["release"] != "0.19.0"
        or config["wheel"]
        != "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"
        or cf.cd.REVISION != model.name
        or version("particlegan") != "0.19.0"
    ):
        raise ValueError("Changed release")
    for lab, k, amt, h, _ in requests(v, model):
        if k == "blank" and h not in old:
            raise ValueError("Blank not in archive")
        rows.append([lab, k, amt, h, h in old])
    t = pd.DataFrame(
        rows, columns=["state", "key", "amount", "prompt_hash", "archived"]
    )
    validate(t, v)
    save(INDEX, t, check)
    print(
        D,
        len(t),
        "reused",
        t.archived.sum(),
        "new",
        len(t) - t.archived.sum(),
        flush=True,
    )
    return t, old, v


def validate(t, v):
    if (
        t.duplicated(["state", "key", "amount"]).any()
        or t[t.key != "blank"].prompt_hash.duplicated().any()
        or len(t) != len(AMOUNTS) * len(STATES) * (1 + len(v))
    ):
        raise ValueError("Incomplete or repeated prompts")
    idx = 0
    for amt in AMOUNTS:
        for lab in STATES:
            q = t.iloc[idx : idx + 1 + len(v)]
            if (
                list(q.key) != ["blank", *v.key]
                or not q.state.eq(lab).all()
                or not q.amount.eq(amt).all()
            ):
                raise ValueError("Cell state order")
            idx += len(q)


def env():
    paths = [
        INDEX,
        P / "inputs.json",
        cf.OUT / "profiles.json",
        cf.OUT / "inference.json",
        HERE / "context_forward.py",
        HERE / "three_net.py",
        L / "cell_state/study.py",
        L / "cell_state/encode.py",
        L / "generate.py",
    ]
    return {
        "files": {p.name: stamp(p) for p in paths},
        "model": cf.expected(),
        "study": D,
        "amounts": list(AMOUNTS),
        "width": cf.WIDTH,
    }


def checks(t, bits):
    if bits.shape != (len(t), 2, cf.WIDTH) or bits.dtype != np.uint16:
        raise ValueError("Representation shape")
    _, idx, back = np.unique(
        t.prompt_hash.to_numpy(str), return_index=True, return_inverse=True
    )
    np.testing.assert_array_equal(bits[idx[back]], bits)
    info = {}
    for a in AMOUNTS:
        u = cf.unpack(bits[t.amount.eq(a).to_numpy()])
        if not np.isfinite(u).all() or (np.linalg.norm(u, axis=-1) <= 0).any():
            raise ValueError("Nonfinite responses")
        h = u[:, 0].reshape(len(STATES), -1, cf.WIDTH).astype(float)
        h /= np.linalg.norm(h, axis=-1, keepdims=True)
        sim = (h[:1] * h).sum(-1)
        if sim.min() < 0.999:
            raise ValueError("Drug text changed between cell inputs")
        info[f"{a:g}"] = {
            "min": float(sim.min()),
            "aligned": int(np.all(h == h[:1], axis=(0, 2)).sum()),
        }
    return {
        "sha": hashlib.sha256(bits.astype("<u2").tobytes()).hexdigest(),
        "prefix": info,
        "unique": len(idx),
        "archived": int(t.archived.sum()),
    }


def stored():
    t = table(INDEX)
    v = base.frozen()
    validate(t, v)
    meta = json.loads((G / "receipt.json").read_text())
    if meta["setup"] != env() or not meta["verified"]:
        raise ValueError("Changed setup")
    with np.load(G / "states.npz", allow_pickle=False) as db:
        np.testing.assert_array_equal(db["hashes"], t.prompt_hash.to_numpy(str))
        bits = db["states"]
    if checks(t, bits) != meta["checks"]:
        raise ValueError("Changed CellGemma output")
    return t, bits


def run(model, folder, device, check, fresh):
    import study
    import torch
    from encode import emit, save_row
    from transformers import AutoModelForCausalLM

    t, old, v = inputs(model, True)
    if not __debug__ or folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Require assertions and a cache outside project")
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    net = AutoModelForCausalLM.from_pretrained(
        model, device_map={"": device}, dtype=torch.bfloat16
    ).eval()
    observed = {
        "revision": model.name,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "attention": net.config._attn_implementation,
        "hardware": torch.cuda.get_device_name(device),
        "precision": "bfloat16",
        "positions": ["pre_source", "last"],
        "batch": 1,
    }
    setup = env()
    if observed != setup["model"] or net.config.hidden_size != cf.WIDTH:
        raise ValueError("Model configuration differs")
    meta = folder / "manifest.json"
    if meta.exists() and json.loads(meta.read_text()) != setup:
        raise ValueError("Changed cache setup")
    meta.write_text(json.dumps(setup, sort_keys=True))
    test = set(t[t.key == "blank"].prompt_hash)
    for _, q in t[(t.key != "blank") & t.archived].groupby(["state", "amount"]):
        test.add(q.prompt_hash.iloc[0])
    start = time.monotonic()
    with torch.inference_mode(), patch.object(study, "snapshot", return_value=model):

        def new(h, txt):
            b = emit(net.model, device, study.encoded({h: txt})[h])
            if (
                b.shape != (2, cf.WIDTH)
                or b.dtype != np.uint16
                or not np.isfinite(cf.unpack(b)).all()
            ):
                raise ValueError("Bad output")
            return b

        verified = set()
        for *_, h, txt in requests(v, model):
            if h in test and h not in verified:
                np.testing.assert_array_equal(new(h, txt), old[h])
                verified.add(h)
        if verified != test:
            raise ValueError("Incomplete model control")
        print(D, "replayed", len(verified), "model controls", flush=True)
        out = []
        for i, ((label, key, amt, h, txt), r) in enumerate(
            zip(requests(v, model), t.itertuples(), strict=True)
        ):
            if (label, key, amt, h) != (r.state, r.key, r.amount, r.prompt_hash):
                raise ValueError("Changed prompt")
            path = folder / (h + ".npy")
            if h in old and not fresh:
                value = old[h]
            elif path.is_file() and not fresh:
                value = np.load(path, allow_pickle=False)
            else:
                value = new(h, txt)
                if h in old:
                    np.testing.assert_array_equal(value, old[h])
                save_row(folder, h, value)
            out.append(value)
            if i % 100 == 0:
                print(
                    D,
                    amt,
                    label,
                    i + 1,
                    len(t),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    bits = np.stack(out)
    receipt = {"setup": setup, "checks": checks(t, bits), "verified": sorted(verified)}
    save(G / "receipt.json", receipt, check)
    if not check:
        np.savez_compressed(
            G / "states.npz", hashes=t.prompt_hash.to_numpy(str), states=bits
        )
    _a, u = stored()
    np.testing.assert_array_equal(bits, u)
    print(D, receipt["checks"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    if a.cache is None:
        inputs(a.model, a.check)
    else:
        run(a.model, a.cache, a.device, a.check, a.fresh)
