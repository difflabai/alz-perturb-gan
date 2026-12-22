"""Check the same molecules with and without names on each fixed tissue profile."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_panel as panel
    from blood_pressure_panel import HERE, D, P, active, publish, stamp
with local_imports():
    import active_receipts
    import second_gene as f
    from second_gene import STATES, bf, mi, read
require_local(panel, active, f, bf, mi, active_receipts)
if D == "osteo":
    with local_imports():
        import pressure_infer as bone
    require_local(bone, bone.hip)
TYPES = ("formation", "breakdown") if D == "osteo" else (D,)
PROFILES = STATES[1:]
RECEIPT = P / "predictions.json"
STATS = P / "diagnostics.csv"
ENV = json.loads((f.P / "receipts.json").read_bytes())["environment"]


def context():
    if D == "osteo":
        x, t, data = bone.frozen()
        prior = read(bone.P / "diagnostics.csv")
        if tuple(t) != TYPES:
            raise ValueError("Bone order changed")
        return t, ["blank", *x.key], data, prior
    keys, t, v = f.frozen()
    return (
        {D: t.set_index("gene", verify_integrity=True)[list(PROFILES)]},
        keys,
        {D: v},
        read(f.P / "diagnostics.csv").assign(tissue=D),
    )


def history(prior, ids, v):
    out = {}
    for q in prior.itertuples():
        k = (q.tissue, q.state, q.prompt_hash)
        if k in out or q.key not in ids:
            raise ValueError("Reference collision")
        out[k] = v[q.tissue][q.state][ids.index(q.key)]
    return out


def prompts(model, x):
    if model.name != bf.SNAPSHOT:
        raise ValueError("Wrong model")
    rows = []
    with local_imports():
        sys.path.insert(0, str(f.f.cf.CODE))
        for t in TYPES:
            folder = bone.b.F / t if D == "osteo" else f.cd.OUT
            rows.extend((t, *q) for q in f.f.cf.prompts(x, folder, model))
    if [(t, s, k) for t, s, k, _, _ in rows] != [
        (t, s, k) for t in TYPES for s in STATES for k in ["blank", *x.key]
    ] or len({h for t, s, k, h, p in rows}) != len(rows):
        raise ValueError("Unexpected prompts")
    return rows


def validate(stats, keys, states, previous):
    cols = ["tissue", "state", "key"]
    if (
        list(stats[cols].itertuples(index=False, name=None))
        != [(t, s, k) for t in TYPES for s in STATES for k in keys]
        or not stats.prompt_hash.is_unique
        or not stats.confirmed.all()
    ):
        raise ValueError("Missing predictions")
    for r in stats.itertuples():
        old = (r.tissue, r.state, r.prompt_hash) in previous
        if old != r.reused or r.key == "blank" and not old:
            raise ValueError("Original prompt mismatch")
    for t in TYPES:
        for s in STATES:
            v = stats[(stats.tissue == t) & (stats.state == s)]
            if len(v) != len(keys) or not states[t].index.is_unique:
                raise ValueError("Incomplete tissue")
    if D == "osteo" and int(stats.reused.sum()) != 48:
        raise ValueError("Changed bone prompt")
    if D == "copd" and int(stats.reused.sum()) < 8:
        raise ValueError("Expected a repeated lung drug")


def check_values(v, t, s, keys, stats, g, old):
    group = stats[(stats.tissue == t) & (stats.state == s)]
    f.verify(v, group, keys, g)
    for i, row in enumerate(group.itertuples()):
        if row.reused:
            np.testing.assert_array_equal(v[i], old[t, s, row.prompt_hash])
    return bf.data_hash(v)


def metadata(keys, states, digests):
    files = [
        panel.RECEIPT,
        HERE / "second_gene.py",
        HERE / "blood_first.py",
        HERE / "active_receipts.py",
        Path(__file__),
        STATS,
    ]
    if D == "osteo":
        files.extend(
            [bone.RECEIPT, HERE / "hip_infer.py", HERE / "formation_bridge.py"]
        )
    return {
        "environment": ENV,
        "keys": keys,
        "digests": digests,
        "genes": {k: list(v.index) for k, v in states.items()},
        "files": {str(p.relative_to(HERE)): stamp(p) for p in files},
    }


def frozen():
    x = panel.data()
    t, ids, v, prior = context()
    old = history(prior, ids, v)
    keys = ["blank", *x.key]
    stats = read(STATS)
    validate(stats, keys, t, old)
    out = {}
    digests = {}
    for kind in TYPES:
        out[kind] = {}
        for s in STATES:
            label = kind + "_" + s
            with np.load(P / (label + ".npz"), allow_pickle=False) as data:
                a = data["vectors"]
            digests[label] = check_values(a, kind, s, keys, stats, t[kind], old)
            out[kind][s] = a.astype(float)
    publish(RECEIPT, metadata(keys, t, digests), True)
    return x, t, out


def repeat(net, tok, text, vocab, device, digest, cache=None):
    if cache:
        p = cache / (digest + ".npz")
        if p.exists():
            with np.load(p, allow_pickle=False) as saved:
                v = saved["vectors"]
                if (
                    saved["digest"].item() != bf.data_hash(v)
                    or saved["prompt"].item() != digest
                ):
                    raise ValueError("Cache mismatch")
                return v, json.loads(saved["stats"].item())
    v, stats = f.infer(net, tok, text, vocab, device)
    y, other = f.infer(net, tok, text, vocab, device)
    np.testing.assert_array_equal(v, y)
    if stats != other:
        raise ValueError("Prediction did not repeat")
    if cache:
        tmp = p.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            vectors=v,
            digest=bf.data_hash(v),
            prompt=digest,
            stats=json.dumps(stats, allow_nan=False, sort_keys=True),
        )
        tmp.replace(p)
    return v, stats


@torch.inference_mode()
def run(model, device, wheel, cache=None, check=False, inspect=False):
    active.audit(wheel)
    active_receipts.run(True, None)
    x = panel.data()
    states, ids, v, prior = context()
    old = history(prior, ids, v)
    keys = ["blank", *x.key]
    batch = prompts(model, x)
    status = pd.DataFrame(
        [
            {
                "tissue": t,
                "state": s,
                "key": k,
                "prompt_hash": h,
                "reused": (t, s, h) in old,
                "confirmed": True,
            }
            for t, s, k, h, _ in batch
        ]
    )
    validate(status, keys, states, old)
    print(
        D, len(keys), len(batch), "prompts", sum(status.reused), "previous", flush=True
    )
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(
        read(HERE / "multi/tokens.csv.gz"), mi.tokens(tok, model)
    )
    if env != ENV:
        raise ValueError("Run environment changed")
    if cache:
        if check or cache.resolve().is_relative_to(HERE.parents[2]):
            raise ValueError("Cache only allowed outside checkout during generation")
        cache.mkdir(parents=True, exist_ok=True)
        path = cache.resolve() / "cache.json"
        publish(
            path,
            {
                "inputs": stamp(panel.RECEIPT),
                "code": stamp(Path(__file__)),
                "env": env,
                "genes": {k: list(v.index) for k, v in states.items()},
                "prompts": list(status.prompt_hash),
            },
            any(cache.iterdir()),
        )
    stats = []
    digests = {}
    for t in TYPES:
        for s in STATES:
            label = t + "_" + s
            group = [r for r in batch if r[:2] == (t, s)]
            vocab = bf.sign_vocab(tok, list(states[t].index), group[0][-1])
            vectors = []
            for _, _, key, h, text in group:
                y, info = repeat(net, tok, text, vocab, device, h, cache)
                stats.append(
                    dict(
                        tissue=t,
                        state=s,
                        key=key,
                        prompt_hash=h,
                        reused=(t, s, h) in old,
                        confirmed=True,
                        **info,
                    )
                )
                vectors.append(y)
                if len(stats) % 10 == 0:
                    print(D, label, len(stats), "/", len(batch), flush=True)
            a = np.stack(vectors)
            digests[label] = check_values(
                a, t, s, keys, pd.DataFrame(stats), states[t], old
            )
            file = P / (label + ".npz")
            if check:
                with np.load(file, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["vectors"], a)
            else:
                np.savez_compressed(file, vectors=a)
    df = pd.DataFrame(stats)
    validate(df, keys, states, old)
    publish(STATS, df, check)
    publish(RECEIPT, metadata(keys, states, digests), check)
    frozen()
    print(D, len(stats), "prompts each confirmed twice")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", nargs="?", type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--inspect", action="store_true")
    args = cli.parse_args()
    if args.model and args.wheel:
        run(**vars(args))
    elif args.check and not (args.model or args.wheel or args.cache or args.inspect):
        frozen()
    else:
        cli.error("Pass model and wheel or --check")
