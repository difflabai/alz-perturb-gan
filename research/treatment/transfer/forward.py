"""Last prompt and pre-source vectors using the locked ParticleGAN profiles."""

import argparse
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from cohort import PROJECTS, cache, folder, held, therapy

# isort: off
from encode import emit, save_row, unpack
from study import PROFILES, REVISION, batches, digest, encoded, snapshot
from trial_rank import model_tables, save
# isort: on


def contexts(s):
    _, x = model_tables(s)
    trial = pd.read_csv(
        therapy(s) / "profiles.csv.gz",
        index_col="gene",
        float_precision="round_trip",
        keep_default_na=False,
    )
    pd.testing.assert_frame_equal(x[trial.columns], trial, check_exact=True)
    return therapy(s).parent / "cell_state"


def inputs(d, model_dir, panel, states=PROFILES):
    home = contexts(d)
    t = panel.set_index(panel.name + "@" + panel.um)
    if not t.index.is_unique:
        raise ValueError("Ambiguous prompt")
    for _, cfg, strings, _ in batches(
        home, model_dir, panel=panel.to_dict("records"), seeds=(61,)
    ):
        if cfg["profile"] not in states:
            continue
        prompts = dict(zip(cfg["keys"], strings, strict=True))
        if cfg["revision"] != REVISION or prompts.pop("blank2") != prompts["blank1"]:
            raise ValueError("Blank or revision")
        keys = ["blank", *t.key]
        hashes = {digest(prompts[k]): prompts[k] for k in ["blank1", *t.index]}
        if len(hashes) != len(keys):
            raise ValueError("Repeated prompt")
        args = encoded(hashes)
        for k, (h, (ids, i)) in zip(keys, args.items(), strict=True):
            yield (
                {
                    "state": cfg["profile"],
                    "key": k,
                    "hash": h,
                    "tokens": len(ids),
                    "prefix": i,
                    "token_sha": hashlib.sha256(
                        ids.astype("<i8").tobytes()
                    ).hexdigest(),
                },
                (ids, i),
            )


def load_model(device):
    torch.set_num_threads(1)
    return AutoModelForCausalLM.from_pretrained(
        snapshot(), device_map={"": device}, dtype=torch.bfloat16
    ).eval()


def environment(net, device):
    return {
        "revision": REVISION,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "attention": net.config._attn_implementation,
        "hardware": torch.cuda.get_device_name(device),
        "precision": "bfloat16",
        "positions": ["pre_source", "last"],
        "batch": 1,
    }


def vectors(records, net, device, group):
    area = cache() / "vectors"
    area.mkdir(exist_ok=True, parents=True)
    stamp = area / "config.json"
    meta = environment(net, device)
    if stamp.exists() and json.loads(stamp.read_text()) != meta:
        raise ValueError("Environment mismatch")
    stamp.write_text(json.dumps(meta, sort_keys=True))
    t0 = time.monotonic()
    for j, (row, pair) in enumerate(records):
        h = row["hash"]
        path = area / (h + ".npy")
        if path.exists():
            z = np.load(path, allow_pickle=False)
        else:
            z = emit(net.model, device, pair)
            save_row(area, h, z)
        if z.shape != (2, 2560) or not np.isfinite(unpack(z)).all():
            raise ValueError("Invalid hidden state")
        if j % 100 == 0:
            np.testing.assert_array_equal(z, emit(net.model, device, pair))
            print(
                group, j, row["state"], round(time.monotonic() - t0, 1), "s", flush=True
            )
        yield row, z


def audit(t, z):
    if z.shape != (len(t), 2, 2560) or not np.isfinite(unpack(z)).all():
        raise ValueError("Bad state")
    for key, v in t.groupby("key"):
        if tuple(v.state) != PROFILES:
            raise ValueError("Profile coverage")
        u = unpack(z[v.index, 0]).astype(float)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        if (u @ u.T).min() < 0.999:
            raise ValueError("Pre-source vector changed for " + key)


def run(args):
    net = load_model(args.device) if args.forward else None
    for d in PROJECTS:
        folder(d).mkdir(exist_ok=True, parents=True)
        panel = held(d)
        save(folder(d) / "trial_inputs.csv", panel, args.write)
        records = list(inputs(d, snapshot(), panel))
        table = pd.DataFrame([r for r, _ in records])
        save(folder(d) / "contexts.csv", table, args.write)
        path = folder(d) / "cellgemma.npz"
        hashes = table["hash"].to_numpy(dtype=str)
        if net is not None:
            z = np.stack([bits for _, bits in vectors(records, net, args.device, d)])
            audit(table, z)
            if args.write:
                np.savez_compressed(path, states=z, hashes=hashes)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(hashes, saved["hashes"])
            if net is not None:
                np.testing.assert_array_equal(z, saved["states"])
            z = saved["states"]
        audit(table, z)
        meta = (
            environment(net, args.device)
            if net is not None
            else json.loads((folder(d) / "environment.json").read_text())
        )
        meta.update(
            {
                "bits": hashlib.sha256(z.astype("<u2").tobytes()).hexdigest(),
                "rows": len(table),
                "revision": REVISION,
            }
        )
        save(folder(d) / "environment.json", meta, args.write)
        print(d, len(panel) - 2, "held comparisons", len(table), "vectors", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--forward", action="store_true")
    ap.add_argument("--write", action="store_true")
    run(ap.parse_args())
