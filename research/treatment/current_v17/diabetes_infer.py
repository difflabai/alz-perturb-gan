"""Match the eight drugs to the previous screen and repeat only changed CellGemma calls."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_infer as extra
    import additional_rank as prior
    import formulation_infer as i
    import metabolic_infer as older
require_local(i, i.u, i.f, older, extra, prior)
D, HERE, read, publish, stamp = i.D, i.HERE, i.read, i.publish, i.stamp
P = HERE / "diabetes_choice"
PLAN = HERE / "DIABETES_CHOICE_PLAN.md"
LOCK = P / "predictions.json"
REQUEST = P / "requests.json"
SGLT = (
    "bexagliflozin",
    "canagliflozin",
    "dapagliflozin",
    "empagliflozin",
    "ertugliflozin",
)
DPP = ("linagliptin", "saxagliptin", "sitagliptin")
PRIMARY = ("dapagliflozin" if D == "alz" else "empagliflozin", "sitagliptin")
T = i.u.INPUT
BASE = (older.P, extra.P)


def panel():
    active = (
        read(extra.P / "scores.csv")
        .set_index("drug", verify_integrity=True)
        .loc[list(SGLT + DPP)]
    )
    x = pd.concat(
        [read(p / "panel.csv") for p in BASE], ignore_index=True
    ).drop_duplicates()
    x = x.set_index("key", verify_integrity=True).loc[active.parent].reset_index()
    if (
        x.name.str.removesuffix(" anhydrous").tolist() != list(SGLT + DPP)
        or not x.inchikey.is_unique
        or not x.um.eq(1).all()
        or not x.key.is_unique
    ):
        raise ValueError("Different drug question")
    return x


def archived(x, left):
    # Check all shared calls, including the common blank and canagliflozin.
    targets = ["blank", *x.key]
    data = {s: {} for s in i.STATES}
    for labels, tissue, raw in (older.frozen(), extra.frozen()):
        j = tissue.set_index("gene", verify_integrity=True)[list(i.STATES[1:])]
        pd.testing.assert_frame_equal(left, j, check_exact=True, check_dtype=False)
        if len(labels) != len(set(labels)):
            raise ValueError("Repeated label")
        for idx, k in enumerate(labels):
            if k not in targets:
                continue
            for s in i.STATES:
                v = raw[s][idx]
                np.testing.assert_array_equal(data[s].setdefault(k, v), v)
    return {s: np.stack([z[k] for k in targets]) for s, z in data.items()}


def profiles():
    i.u.frozen()
    a, b = [i.values(i.DAILY, T, flag) for flag in (False, True)]
    pd.testing.assert_frame_equal(
        a[["direct", "projected"]], b[["direct", "projected"]], check_exact=True
    )
    return a, b


def questions(model, x):
    if model.name != i.bf.SNAPSHOT:
        raise ValueError("Wrong model revision")
    fields = ["state", "key", "prompt_hash"]
    logs = pd.concat(
        [read(p / "diagnostics.csv")[fields] for p in BASE]
    ).drop_duplicates()
    seen = logs.set_index(fields[:2], verify_integrity=True).prompt_hash
    with local_imports():
        sys.path.insert(0, str(i.f.f.cf.CODE))
        old = list(i.f.f.cf.prompts(x, i.prior(T), model))
        new = list(i.f.f.cf.prompts(x, i.P / T, model))
    expected = [(s, k) for s in i.STATES for k in ["blank", *x.key]]
    if any([v[:2] for v in q] != expected for q in (old, new)):
        raise ValueError("Changed prompt order")
    tasks = []
    ledger = []
    for (s, k, p, a), (_, _, q, b) in zip(old, new, strict=True):
        if p != seen.at[(s, k)] or (s != "generated" and (p != q or a != b)):
            raise ValueError("Changed control or molecule")
        if s == "generated":
            tasks.append((k, q, b))
            ledger.append(dict(key=k, prior=p, current=q, **i.shifted(a, b)))
    if len({h for _, h, _ in tasks}) != 9:
        raise ValueError("Different requests")
    return pd.DataFrame(ledger), tasks


def receipt():
    files = [
        PLAN,
        i.u.LOCK,
        Path(__file__),
        HERE / "formulation_infer.py",
        HERE / "second_gene.py",
        HERE / "context_forward.py",
        P / "prompts.csv",
        extra.P / "scores.csv",
        *[
            p / k
            for p in BASE
            for k in ("predictions.json", "panel.csv", "diagnostics.csv")
        ],
    ]
    return {
        "disease": D,
        "tissue": T,
        "environment": i.ENV,
        "files": {str(f.relative_to(HERE)): stamp(f) for f in files},
    }


def prepare(model, check):
    P.mkdir(exist_ok=True)
    a, b = profiles()
    x = panel()
    prior.frozen()
    archived(x, a)
    table, tasks = questions(model, x)
    publish(P / "prompts.csv", table, check)
    publish(REQUEST, receipt(), check)
    print(D, len(tasks), "requests including blank", flush=True)
    return tasks, b


def evidence(v):
    return {
        "requests": stamp(REQUEST),
        "calls": stamp(P / "diagnostics.csv"),
        "tensors": i.bf.data_hash(v),
    }


def frozen():
    a, b = profiles()
    x = panel()
    if json.loads(REQUEST.read_bytes()) != receipt():
        raise ValueError("Changed inputs")
    q = read(P / "prompts.csv")
    diag = read(P / "diagnostics.csv")
    pd.testing.assert_frame_equal(q[["key", "current"]], diag[["key", "current"]])
    with np.load(P / "generated.npz", allow_pickle=False) as z:
        v = z["vectors"]
    i.f.verify(v, diag, ["blank", *x.key], b)
    if not diag.repeated.all() or json.loads(LOCK.read_bytes()) != evidence(v):
        raise ValueError("Unverified outputs")
    return x, a, b, archived(x, a), v.astype(float)


@torch.inference_mode()
def run(model, device, check):
    tasks, b = prepare(model, True)
    tok, net, env = i.bf.load(model, device)
    if env != i.ENV:
        raise ValueError("Different model or environment")
    pd.testing.assert_frame_equal(
        read(HERE / "multi/tokens.csv.gz"), i.mi.tokens(tok, model)
    )
    vocab = i.bf.sign_vocab(tok, list(b.index), tasks[0][-1])
    vectors = []
    stats = []
    for k, q, prompt in tasks:
        v, row = i.repeat(net, tok, prompt, vocab, device, q, None)
        vectors.append(v)
        stats.append(dict(key=k, current=q, repeated=True, **row))
        print(D, k, len(stats), "/", len(tasks), flush=True)
    a = np.stack(vectors)
    if check:
        with np.load(P / "generated.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["vectors"], a)
    else:
        np.savez_compressed(P / "generated.npz", vectors=a)
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    publish(LOCK, evidence(a), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--saved", action="store_true")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.saved:
        frozen()
    else:
        if not args.model or not args.wheel:
            cli.error("Provide model and --wheel")
        i.u.fit.setup(args.wheel)
        if args.prepare:
            prepare(args.model, args.check)
        else:
            run(args.model, args.device, args.check)
