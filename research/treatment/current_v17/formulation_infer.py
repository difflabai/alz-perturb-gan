"""Ask CellGemma the same questions with the v17 profile. Keep the matching v21 call fixed."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_profiles as u
    import second_gene as f
    from second_gene import bf, mi
require_local(u, f, bf, mi)
P, HERE, D, read, publish, stamp = u.P, u.HERE, u.D, u.read, u.publish, u.stamp
STATES = f.STATES
V = {u.OLD: "v21", u.NEW: "v17"}
DAILY = "trials"
BP = "pressure"
SIX = (
    "amlodipine",
    "chlorthalidone",
    "hydrochlorothiazide",
    "lisinopril",
    "losartan",
    "valsartan",
)
TABLES = [
    (DAILY, u.INPUT),
    *[(BP, t) for t in (("formation", "breakdown") if D == "osteo" else (u.INPUT,))],
]
LOCK = P / "predictions.json"
RECEIPT = P / "requests.json"
ENV = json.loads((f.P / "receipts.json").read_bytes())["environment"]


def panel(source):
    if source == DAILY:
        x = read(HERE / "everyday/panel.csv")
    else:
        file = P / "molecules.csv"
        if (
            source != BP
            or stamp(file)
            != "66abb355bdf9aaf851a1d0f57c3cbc2aeac36f65ff6bb82be0a663ee670911f1"
        ):
            raise ValueError("Use the archived blood pressure structures")
        all_drugs = read(file)
        x = (
            all_drugs[all_drugs.name.str.removesuffix(" anhydrous").isin(SIX)]
            .sort_values("name")
            .reset_index(drop=True)
        )
        if tuple(x.name.str.removesuffix(" anhydrous")) != SIX:
            raise ValueError("Missing blood pressure medicine")
    if (
        not x.key.is_unique
        or not x.inchikey.is_unique
        or not x.um.eq(1).all()
        or len(x) != (f.PANELS[D][0] if source == DAILY else 6)
    ):
        raise ValueError("Different drugs")
    return x


def prior(t):
    if t == u.INPUT:
        return u.c.OUT
    return HERE / "formation_bridge" / t


def values(source, t, new):
    vocab = read(HERE / "multi/tokens.csv.gz").set_index("gene", verify_integrity=True)
    if source == BP and D == "osteo":
        form = HERE / "formation_bridge/differences.csv.gz"
        subset = read(form).gene
        vocab = vocab.loc[vocab.index.isin(subset)]
    folder = u.INPUT if t == "breakdown" else t
    root = (
        P / folder
        if new
        else (HERE / "formation_bridge" if t == "formation" else u.c.OUT)
    )
    a = read(root / "differences.csv.gz").set_index("gene", verify_integrity=True)
    if len(vocab) < 4000:
        raise ValueError("Too few tokens")
    out = a.loc[vocab.index, list(STATES[1:])]
    if not new and t != "formation":
        pd.testing.assert_frame_equal(out, vocab[list(STATES[1:])], check_exact=True)
    return out


def profiles(text):
    source, tail = text.split("\n\nSource: ")[1].split("\n\nMean Global prediction: ")
    second = tail.split("\nTarget: ")[0]
    parts = [s.split() for s in (source, second)]
    if any(len(v) != 1000 or len(set(v)) != 1000 for v in parts):
        raise ValueError("Unexpected profile")
    return parts


def shifted(one, two):
    x, y = map(profiles, [one, two])
    out = {}
    for name, a, b in zip(("source", "mean"), x, y, strict=True):
        out[name + "_replaced"] = len(set(a) - set(b))
        out[name + "_moved"] = sum(i != j for i, j in zip(a, b, strict=True))
    return out


def queries(model, probe=False):
    if model.name != bf.SNAPSHOT:
        raise ValueError("Wrong revision")
    old = read(f.P / "diagnostics.csv").set_index(
        ["state", "key"], verify_integrity=True
    )
    ledger = []
    tasks = []
    for source, t in TABLES:
        x = panel(source)
        base = values(source, t, False)
        if not probe:
            other = values(source, t, True)
            pd.testing.assert_frame_equal(
                base[["direct", "projected"]],
                other[["direct", "projected"]],
                check_exact=True,
            )
        with local_imports():
            sys.path.insert(0, str(f.f.cf.CODE))
            left = list(f.f.cf.prompts(x, prior(t), model))
            right = left if probe else list(f.f.cf.prompts(x, P / t, model))
        keys = ["blank", *x.key]
        expected = [(s, k) for s in STATES for k in keys]
        if [r[:2] for r in left] != expected or [r[:2] for r in right] != expected:
            raise ValueError("Input order")
        for (s, k, p, a), (_, _, q, b) in zip(left, right, strict=True):
            if s != "generated" and a != b:
                raise ValueError("Changes to controls")
            if source == DAILY and old.at[(s, k), "prompt_hash"] != p:
                raise ValueError("Trial prompt changed")
            if s == "generated":
                tasks.append((source, t, k, q, b, base))
                ledger.append(
                    dict(
                        panel=source,
                        tissue=t,
                        key=k,
                        prior=p,
                        current=q,
                        **shifted(a, b),
                    )
                )
    return pd.DataFrame(ledger), tasks


def identity():
    files = [
        u.LOCK,
        P / "molecules.csv",
        HERE / "everyday/panel.csv",
        f.P / "receipts.json",
        HERE / "second_gene.py",
        HERE / "blood_first.py",
        HERE / "context_forward.py",
        Path(__file__),
        P / "prompts.csv",
    ]
    return {
        "study": D,
        "environment": ENV,
        "files": {str(k.relative_to(HERE)): stamp(k) for k in files},
    }


def prepare(model, check=False, probe=False):
    if not probe:
        u.frozen()
    table, tasks = queries(model, probe)
    if not probe:
        publish(P / "prompts.csv", table, check)
        publish(RECEIPT, identity(), check)
    print(
        D, len(tasks), "rows,", table.current.nunique(), "distinct prompts", flush=True
    )
    return tasks


def repeat(net, tok, text, vocab, device, digest, cache):
    if cache:
        p = cache / (digest + ".npz")
        if p.exists():
            with np.load(p, allow_pickle=False) as saved:
                v = saved["vectors"]
                if (
                    saved["digest"].item() != bf.data_hash(v)
                    or saved["prompt"].item() != digest
                    or saved["code"].item() != stamp(RECEIPT)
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
            code=stamp(RECEIPT),
        )
        tmp.replace(p)
    return v, stats


def archive(digests):
    return {
        "inputs": stamp(RECEIPT),
        "calls": stamp(P / "diagnostics.csv"),
        "digests": digests,
    }


def frozen():
    u.frozen()
    if json.loads(RECEIPT.read_text()) != identity():
        raise ValueError("Changed inputs")
    prompts = read(P / "prompts.csv")
    stats = read(P / "diagnostics.csv")
    pd.testing.assert_frame_equal(
        prompts[["panel", "tissue", "key", "current"]],
        stats[["panel", "tissue", "key", "current"]],
    )
    if not stats.repeated.all():
        raise ValueError("Unconfirmed calls")
    hashes = {}
    out = {}
    previous = {}
    for source, t in TABLES:
        stem = source + "_" + t
        keys = ["blank", *panel(source).key]
        rows = stats[(stats.panel == source) & (stats.tissue == t)]
        with np.load(P / (stem + ".npz"), allow_pickle=False) as z:
            v = z["vectors"]
        f.verify(v, rows, keys, values(source, t, True))
        for k, vec in zip(rows.current, v, strict=True):
            np.testing.assert_array_equal(previous.setdefault(k, vec), vec)
        hashes[stem] = bf.data_hash(v)
        out[source, t] = v.astype(float)
    if json.loads(LOCK.read_text()) != archive(hashes):
        raise ValueError("Changed outputs")
    return out


@torch.inference_mode()
def run(model, cache, device, check):
    tasks = prepare(model, True)
    if cache:
        if check or cache.resolve().is_relative_to(HERE.parents[2]):
            raise ValueError("Only cache new calls externally")
        cache.mkdir(parents=True, exist_ok=True)
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(
        read(HERE / "multi/tokens.csv.gz"), mi.tokens(tok, model)
    )
    if env != ENV:
        raise ValueError("Environment changed")
    hashes = {}
    stats = []
    memory = {}
    for source, t in TABLES:
        rows = [r for r in tasks if r[:2] == (source, t)]
        example = rows[0]
        vocab = bf.sign_vocab(tok, list(example[-1].index), example[-2])
        vectors = []
        for _, _, k, q, text, table in rows:
            if q not in memory:
                memory[q] = repeat(net, tok, text, vocab, device, q, cache)
            v, state = memory[q]
            vectors.append(v)
            stats.append(
                dict(panel=source, tissue=t, key=k, current=q, repeated=True, **state)
            )
            print(D, t, source, len(stats), "/", len(tasks), flush=True)
        a = np.stack(vectors)
        stem = source + "_" + t
        hashes[stem] = bf.data_hash(a)
        file = P / (stem + ".npz")
        if check:
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["vectors"], a)
        else:
            np.savez_compressed(file, vectors=a)
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    publish(LOCK, archive(hashes), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--saved", action="store_true")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.saved:
        frozen()
    else:
        if not args.model or not args.wheel:
            cli.error("Provide model and --wheel")
        u.fit.setup(args.wheel)
        if args.probe or args.prepare:
            prepare(args.model, args.check, args.probe)
        else:
            run(args.model, args.cache, args.device, args.check)
