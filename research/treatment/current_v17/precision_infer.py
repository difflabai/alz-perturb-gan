"""Is the input sensitivity present before the second gene? Repeat with FP32 computation."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import notation_infer as prev
    from notation_infer import (
        HERE,
        active,
        active_receipts,
        bf,
        f,
        publish,
        read,
        stamp,
    )
require_local(prev, bf, f, active, active_receipts)
TYPES = ("brain",)
SOURCES = [
    prev.RECEIPT,
    prev.P / "prompts.csv",
    prev.P / "panel.csv",
    HERE / "notation_infer.py",
]
N = len(read(prev.P / "prompts.csv").query("state=='generated'"))


def material(model=None):
    x, keys, t, values, extra = prev.frozen()
    orig = values["generated"]
    new = extra["generated"]
    lookup = {k + "_original": orig[i + 1, 0] for i, k in enumerate(x.parent.unique())}
    lookup.update({k: new[i, 0] for i, k in enumerate(keys)})
    log = (
        read(prev.P / "prompts.csv").query("state=='generated'").reset_index(drop=True)
    )
    if set(lookup) != set(log.key) or not log.key.is_unique:
        raise ValueError("Changed archive")
    log = log.drop(columns="state").assign(tissue="brain")
    o = {"brain": np.stack([lookup[k] for k in log.key]).astype("float32")}
    if model:
        _, oldlog = prev.prep.prompts(model, x, prev.prep.vocab(model))
        publish(prev.P / "prompts.csv", oldlog, True)
        table = x.drop_duplicates(["parent", "smiles"]).copy()
        table["key"] = table.parent + "_" + table.version
        z = f.f.cf.prompts(table, prev.prep.cd.OUT, model)
        prompts = [("brain", *r[1:]) for r in z if r[0] == "generated"]
    else:
        prompts = []
    return (
        log,
        prompts,
        o,
        {"brain": list(t.gene)},
        prev.original(),
        {"brain": t.generated.to_numpy(float)},
        x,
    )


P = HERE / "precision"
LOCK = P / "precision.json"
LOG = P / "vectors.csv"
FILES = [
    *SOURCES,
    HERE / "precision_infer.py",
    HERE / "PRECISION_PLAN.md",
    HERE / "second_gene.py",
    HERE / "blood_first.py",
]


def inputs():
    return {str(p.relative_to(HERE)): stamp(p) for p in FILES}


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


class Table(torch.nn.Module):
    """Keep the large embedding on the host. Move just the selected rows."""

    def __init__(self, base):
        super().__init__()
        self.base = base.cpu()

    def forward(self, ids):
        return self.base(ids.cpu()).to(ids.device)


def positive(net, tok, text, vocab, device):
    ids, signs, _ = vocab
    prefix = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(
        device
    )
    seq = torch.cat([prefix, torch.tensor([[signs[0]]], device=device)], 1)
    if tok.encode(text + "+", add_special_tokens=False) != seq[0].tolist():
        raise ValueError("Token alignment")
    logits = f.predict(net, seq)
    q = f.prob(logits, ids)[0]
    return f.normalized(q).astype("float32"), float(q.sum()), int(prefix.shape[1])


def load_record():
    log, _, old, genes, env, _, _ = material()
    init = json.loads(LOCK.read_bytes())
    if (
        init["source"] != inputs()
        or init["original_env"] != env
        or init["diagnostics"] != stamp(LOG)
    ):
        raise ValueError("Changed source or runtime")
    stats = read(LOG)
    pd.testing.assert_frame_equal(
        log[["tissue", "key", "prompt_hash", "tokens"]].reset_index(drop=True),
        stats[["tissue", "key", "prompt_hash", "tokens"]],
    )
    out = {}
    for s in TYPES:
        with np.load(P / (s + ".npz"), allow_pickle=False) as bundle:
            v = bundle["positive"]
        rows = stats[stats.tissue == s]
        if (
            v.dtype != np.float32
            or v.shape != old[s].shape
            or v.shape != (N, len(genes[s]))
            or (v < 0).any()
            or not np.isfinite(v).all()
            or list(map(digest, v)) != list(rows.fp32)
            or list(map(digest, old[s])) != list(rows.bf16)
            or not rows.repeated.all()
            or not rows.replayed.iloc[:2].all()
            or not rows.coverage.between(0, 1.00001, inclusive="right").all()
        ):
            raise ValueError("Check positive vectors")
        np.testing.assert_allclose(v.sum(1), 1, rtol=1e-6)
        out[s] = v
    return out


@torch.inference_mode()
def run(model, wheel, device, check, inspect):
    if not model or not wheel:
        if check and not model and not wheel and not inspect:
            load_record()
            return
        raise ValueError("Provide snapshot and release wheel")
    active.audit(wheel)
    active_receipts.run(True, None)
    log, prompts, old, genes, env, _, _ = material(model)
    if (
        len(prompts) != N * len(TYPES)
        or list(
            log[["tissue", "key", "prompt_hash"]].itertuples(index=False, name=None)
        )
        != [a[:3] for a in prompts]
        or not log.prompt_hash.is_unique
    ):
        raise ValueError("Wrong order")
    for s, k, h, text in prompts:
        if hashlib.sha256(text.encode()).hexdigest() != h:
            raise ValueError("Wrong prompt")
    print("matched", len(prompts), flush=True)
    if inspect:
        return
    tok, net, m = bf.load(model, device)
    if m != env:
        raise ValueError("Original environment")
    # Capture the same first-gene branch, including archived batch size.
    samples = {}
    for s in TYPES:
        batch = [a for a in prompts if a[0] == s]
        vocab = bf.sign_vocab(tok, genes[s], batch[0][3])
        for i, (_, key, h, text) in enumerate(batch[:2]):
            tokids = tok(
                text, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(device)
            paths = torch.cat(
                [tokids.expand(4, -1), torch.tensor(vocab[1], device=device)[:, None]],
                1,
            )
            current = f.normalized(f.prob(f.predict(net, paths), vocab[0])[0]).astype(
                "float32"
            )
            np.testing.assert_array_equal(current, old[s][i])
            samples[s, i] = positive(net, tok, text, vocab, device)[0]
            print(s, key, "original ok", flush=True)
    # Preserve the learned parameters exactly. CPU lookup saves approximately 12 GB at FP32.
    net.model.embed_tokens_per_layer = Table(net.model.embed_tokens_per_layer)
    gc.collect()
    torch.cuda.empty_cache()
    for (s, i), v in samples.items():
        batch = [a for a in prompts if a[0] == s]
        vocab = bf.sign_vocab(tok, genes[s], batch[0][3])
        np.testing.assert_array_equal(
            positive(net, tok, batch[i][3], vocab, device)[0], v
        )
    torch.set_float32_matmul_precision("highest")
    net.float()
    torch.cuda.empty_cache()
    if torch.get_float32_matmul_precision() != "highest" or any(
        p.dtype != torch.float32 for p in net.parameters() if p.is_floating_point()
    ):
        raise ValueError("Wrong compute precision")
    rows = []
    P.mkdir(exist_ok=True)
    for s in TYPES:
        batch = [a for a in prompts if a[0] == s]
        vocab = bf.sign_vocab(tok, genes[s], batch[0][3])
        arr = []
        for i, (_, k, h, text) in enumerate(batch):
            a, p, n = positive(net, tok, text, vocab, device)
            b, q, r = positive(net, tok, text, vocab, device)
            np.testing.assert_array_equal(a, b)
            if n != r or p != q:
                raise ValueError("Different repeats")
            arr.append(a)
            single = samples.get((s, i))
            rows.append(
                {
                    "tissue": s,
                    "key": k,
                    "prompt_hash": h,
                    "tokens": n,
                    "fp32": digest(a),
                    "bf16": digest(old[s][i]),
                    "repeated": True,
                    "replayed": single is not None,
                    "coverage": p,
                    "bf16_single": digest(single) if single is not None else "",
                    "batch_distance": np.abs(single.astype(float) - old[s][i]).sum() / 2
                    if single is not None
                    else "",
                }
            )
            if i % 5 == 0:
                print(s, i, k, flush=True)
        v = np.stack(arr)
        if check:
            with np.load(P / (s + ".npz"), allow_pickle=False) as bundle:
                np.testing.assert_array_equal(v, bundle["positive"])
        else:
            np.savez_compressed(P / (s + ".npz"), positive=v)
    publish(LOG, pd.DataFrame(rows), check)
    publish(
        LOCK,
        {
            "source": inputs(),
            "diagnostics": stamp(LOG),
            "original_env": env,
            "precision": "float32",
            "matmul": torch.get_float32_matmul_precision(),
        },
        check,
    )
    load_record()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--inspect", action="store_true")
    run(**vars(cli.parse_args()))
