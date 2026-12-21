"""Change only the original precision batch size to separate that effect from FP32."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import precision_infer as z
require_local(z)
P = z.P
LOCK = P / "batch.json"
LOG = P / "batch.csv"


def sources():
    return {
        **z.inputs(),
        "precision_batch.py": z.stamp(Path(__file__)),
        "precision.json": z.stamp(z.LOCK),
    }


def tv(a, b):
    return np.abs(a.astype(float) - b).sum(axis=-1) * 0.5


def checked():
    data = json.loads(LOCK.read_bytes())
    if data != {"source": sources(), "diagnostics": z.stamp(LOG)}:
        raise ValueError("Source changed")
    df = z.read(LOG)
    fp = z.load_record()
    _, _, old, _, _, _, _ = z.material()
    checks = z.read(z.LOG)
    pd.testing.assert_frame_equal(
        df[["tissue", "key", "prompt_hash", "tokens"]],
        checks[["tissue", "key", "prompt_hash", "tokens"]],
    )
    out = {}
    for s in z.TYPES:
        with np.load(P / ("batch_" + s + ".npz"), allow_pickle=False) as dat:
            v = dat["positive"]
        sel = df[df.tissue == s]
        head = checks[checks.tissue == s].iloc[:2]
        if (
            v.dtype != old[s].dtype
            or v.shape != old[s].shape
            or not np.isfinite(v).all()
            or (v < 0).any()
            or list(map(z.digest, v)) != list(sel.bf16_single)
            or list(sel.bf16_single.iloc[:2]) != list(head.bf16_single)
            or not sel.replayed.all()
            or not sel.coverage.between(0, 1.00001, inclusive="right").all()
        ):
            raise ValueError("Values changed")
        np.testing.assert_allclose(v.sum(axis=1), 1, rtol=1e-6)
        np.testing.assert_allclose(tv(v, old[s]), sel.batch_distance, atol=1e-13)
        np.testing.assert_allclose(
            tv(v[:2], old[s][:2]), head.batch_distance.astype(float), atol=1e-13
        )
        np.testing.assert_allclose(tv(v, fp[s]), sel.precision_distance, atol=1e-13)
        out[s] = v
    return old, out, fp


@torch.inference_mode()
def run(model, wheel, device, check):
    if not model or not wheel:
        if check and not model and not wheel:
            checked()
            return
        raise ValueError("Supply model and wheel")
    z.active.audit(wheel)
    z.active_receipts.run(True, None)
    fp = z.load_record()
    log, prompts, old, genes, env, _, _ = z.material(model)
    if (
        list(log[["tissue", "key", "prompt_hash"]].itertuples(index=False, name=None))
        != [a[:3] for a in prompts]
        or not log.prompt_hash.is_unique
    ):
        raise ValueError("Wrong prompt order")
    tok, net, m = z.bf.load(model, device)
    if m != env:
        raise ValueError("Environment changed")
    rows = []
    for s in z.TYPES:
        batch = [a for a in prompts if a[0] == s]
        vocab = z.bf.sign_vocab(tok, genes[s], batch[0][3])
        arr = []
        for i, (_, key, h, text) in enumerate(batch):
            if z.hashlib.sha256(text.encode()).hexdigest() != h:
                raise ValueError("Changed prompt")
            ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(
                device
            )
            seq = torch.cat(
                [ids.expand(4, -1), torch.tensor(vocab[1], device=device)[:, None]], 1
            )
            orig = z.f.normalized(z.f.prob(z.f.predict(net, seq), vocab[0])[0]).astype(
                "float32"
            )
            np.testing.assert_array_equal(orig, old[s][i])
            v, p, n = z.positive(net, tok, text, vocab, device)
            arr.append(v)
            rows.append(
                {
                    "tissue": s,
                    "key": key,
                    "prompt_hash": h,
                    "tokens": n,
                    "bf16_single": z.digest(v),
                    "replayed": True,
                    "coverage": p,
                    "batch_distance": tv(v, orig),
                    "precision_distance": tv(v, fp[s][i]),
                }
            )
            if i % 10 == 0:
                print(s, i, key, flush=True)
        v = np.stack(arr)
        if check:
            with np.load(P / ("batch_" + s + ".npz"), allow_pickle=False) as db:
                np.testing.assert_array_equal(v, db["positive"])
        else:
            np.savez_compressed(P / ("batch_" + s + ".npz"), positive=v)
    z.publish(LOG, pd.DataFrame(rows), check)
    z.publish(LOCK, {"source": sources(), "diagnostics": z.stamp(LOG)}, check)
    checked()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
