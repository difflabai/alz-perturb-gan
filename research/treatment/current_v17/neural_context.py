"""Run the pinned CellGemma model on the registered high and low neural tests."""

import argparse
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem

import context_data as cd
import context_forward as cf
from context_data import HERE, ROOT, publish, read, stamp

LAB = ROOT / "neural"
NQ = HERE / "neural_warning"
DOSES = (1, 10)
sys.path.insert(0, str(LAB))
import enroll
from roster import chemistry


def registry(data):
    enroll.check_inputs()
    if stamp(data) != enroll.FILES["hms.sdf"]:
        raise ValueError("Wrong structure registry")
    a = read(LAB / "reagents.csv")
    if a.id.nunique() != 80 or len(a) != 85:
        raise ValueError("Missing drug labels")
    t = (
        a[a.inchikey.ne("")][["id", "drug", "inchikey", "identity"]]
        .drop_duplicates()
        .rename(columns={"drug": "name", "inchikey": "key"})
    )
    t = t.sort_values("key").reset_index(drop=True)
    if not t.id.is_unique or not t.key.is_unique or len(t) != 77:
        raise ValueError("Ambiguous registry")
    raw = {}
    for block in data.read_text(encoding="latin1").split("$$$$"):
        row = dict(re.findall(r"> <(.*?)>\n(.*?)\n", block))
        code = row.get("facility_reagent_id")
        if code not in set(t.id):
            continue
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None or Chem.MolToInchiKey(mol) != row["inchi_key"]:
            raise ValueError("Reagent structure")
        raw.setdefault(code, set()).add(Chem.MolToSmiles(mol, isomericSmiles=True))
    if len(raw) != 77 or max(map(len, raw.values())) != 1:
        raise ValueError("Missing or ambiguous structure")
    t["smiles"] = t.id.map({k: next(iter(v)) for k, v in raw.items()})
    _, t["family"] = chemistry(t)
    return t


def inputs(t, model):
    for level in DOSES:
        for state, key, h, s in cf.prompts(t.assign(um=level), cd.OUT, model):
            yield {"state": state, "key": key, "um": level, "prompt_hash": h}, s


def init(data, model, check):
    cd.configuration()
    cd.frozen()
    t = registry(data)
    table = pd.DataFrame([r for r, _ in inputs(t, model)])
    validate(t, table)
    publish(NQ / "drugs.csv", t, check)
    publish(NQ / "prompts.csv", table, check)
    cf.previous_blank(read(cd.WIDE / "compounds.csv"), model)
    print(
        len(t), t.family.nunique(), len(table), table.prompt_hash.nunique(), flush=True
    )
    return t, table


def validate(t, table):
    _, families = chemistry(t)
    np.testing.assert_array_equal(t.family, families)
    expected = [
        (state, key, level)
        for level in DOSES
        for state in cd.CONTEXTS
        for key in ["blank", *t.key]
    ]
    if list(zip(table.state, table.key, table.um, strict=True)) != expected:
        raise ValueError("Wrong exposure, profile or compound order")
    if (
        table[table.key.eq("blank")].prompt_hash.nunique() != 4
        or table.prompt_hash.nunique() != 620
    ):
        raise ValueError("Prompt collision")


def receipt(t, table, bits, env, blank):
    validate(t, table)
    if (
        env != cf.expected()
        or bits.shape != (len(table), 2, cf.WIDTH)
        or bits.dtype != np.uint16
    ):
        raise ValueError("Runtime or dimensions")
    _, i, u = np.unique(table.prompt_hash, return_index=True, return_inverse=True)
    if not np.array_equal(bits, bits[i[u]]):
        raise ValueError("Inconsistent blank")
    x = cf.unpack(bits).astype(float)
    if not np.isfinite(x).all() or (np.linalg.norm(x, axis=-1) == 0).any():
        raise ValueError("Bad hidden state")
    a = x[:, 0].reshape(len(DOSES), len(cd.CONTEXTS), len(t) + 1, -1)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    agreement = float(np.min((a * a[:, :1]).sum(-1)))
    if agreement < 0.999:
        raise ValueError("Prefix changed by context")
    files = [
        NQ / "prompts.csv",
        NQ / "drugs.csv",
        HERE / "NEURAL_PLAN.md",
        HERE / "neural_context.py",
        HERE / "context_forward.py",
        cd.OUT / "profiles.json",
        LAB / "reagents.csv",
        cd.WIDE / "roster.py",
    ]
    import hashlib

    return {
        "runtime": env,
        "plan": "6dc674997063a8267914b061b1641224ab2fd47a",
        "inputs": {str(f.relative_to(ROOT)): stamp(f) for f in files},
        "model_revision": cd.REVISION,
        "prefix_min_cosine": agreement,
        "blank_replayed": blank,
        "kernel": stamp(cf.CODE / "morphology/kernels.py"),
        "states": hashlib.sha256(bits.astype("<u2").tobytes()).hexdigest(),
    }


def load():
    cd.configuration()
    cd.frozen()
    t = read(NQ / "drugs.csv")
    table = read(NQ / "prompts.csv")
    with np.load(NQ / "hidden.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(table.prompt_hash.to_numpy(str), f["index"])
        bits = f["states"]
    blank = read(cd.WIDE / cf.INDEX).iloc[0].prompt_hash
    if json.loads((NQ / "model.json").read_text()) != receipt(
        t, table, bits, cf.expected(), blank
    ):
        raise ValueError("Changed archived run")
    return t, bits


def forward(t, table, model, cache, check):
    import study
    import torch
    from encode import emit, save_row
    from transformers import AutoModelForCausalLM

    device = "cuda:0"
    if cache.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use external storage")
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    h, s, prev = cf.previous_blank(read(cd.WIDE / "compounds.csv"), model)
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
    if env != cf.expected() or net.config.hidden_size != cf.WIDTH:
        raise ValueError("Wrong model")
    manifest = cache / "manifest.json"
    config = {
        **env,
        "script": stamp(HERE / "neural_context.py"),
        "profiles": stamp(NQ / "prompts.csv"),
    }
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Different run")
    manifest.write_text(json.dumps(config))
    with torch.inference_mode(), patch.object(study, "snapshot", return_value=model):

        def infer(h, text):
            return emit(net.model, device, study.encoded({h: text})[h])

        np.testing.assert_array_equal(infer(h, s), prev)
        print("Archived blank matched", flush=True)
        result = []
        for i, ((item, s), r) in enumerate(
            zip(inputs(t, model), table.to_dict("records"), strict=True)
        ):
            if item != r:
                raise ValueError("Wrong prompt")
            key = item["prompt_hash"]
            f = cache / (key + ".npy")
            if not f.exists():
                save_row(cache, key, infer(key, s))
            result.append(np.load(f, allow_pickle=False))
            if i % 50 == 0:
                print(i + 1, len(table), item["state"], flush=True)
    data = np.stack(result)
    out = receipt(t, table, data, env, h)
    p = NQ / "hidden.npz"
    if check:
        _, old = load()
        np.testing.assert_array_equal(data, old)
    else:
        np.savez_compressed(p, index=table.prompt_hash.to_numpy(str), states=data)
    publish(NQ / "model.json", out, check)
    load()
    print("Verified", len(data), "rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sdf", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    v, table = init(args.sdf, args.snapshot, args.check)
    if args.cache:
        forward(v, table, args.snapshot, args.cache, args.check)
    elif args.check and (NQ / "hidden.npz").exists():
        load()
