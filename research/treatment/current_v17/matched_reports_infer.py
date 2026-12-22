"""Extend the eight locked CellGemma questions to the remaining five tablet structures."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_infer as b
    import diabetes_rank as r
require_local(b, b.i, r, r.r)
i = b.i
D, HERE, read, publish, stamp = b.D, b.HERE, b.read, b.publish, b.stamp
P = HERE / "matched_reports"
PLAN = HERE / "MATCHED_REPORTS_PLAN.md"
ADDITIONS = ["alogliptin", "glimepiride", "glipizide", "omarigliptin", "sotagliflozin"]
STATES = ("new", "direct", "projected", "old")
REQUEST = P / "requests.json"
LOCK = P / "predictions.json"
FILES = [
    PLAN,
    Path(__file__),
    b.REQUEST,
    b.LOCK,
    r.LOCK,
    i.u.LOCK,
    HERE / "diabetes_infer.py",
    HERE / "formulation_rank.py",
    P / "prompts.csv",
    P / "extra.csv",
]


def panel():
    allx = pd.concat(
        [read(p / "panel.csv") for p in b.BASE], ignore_index=True
    ).drop_duplicates()
    names = allx.name.str.removesuffix(" anhydrous")
    if (
        len(allx) != 13
        or not allx.key.is_unique
        or not allx.inchikey.is_unique
        or not allx.um.eq(1).all()
        or set(names) != {*r.DRUGS, *ADDITIONS}
    ):
        raise ValueError("Unexpected compounds")
    old = allx[names.isin(r.DRUGS)].sort_values("key").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        old, b.panel().sort_values("key").reset_index(drop=True)
    )
    return allx[names.isin(ADDITIONS)].sort_values("name").reset_index(drop=True)


def proof():
    return {str(p.relative_to(HERE)): stamp(p) for p in FILES}


def prepare(model, check):
    if model.name != i.bf.SNAPSHOT:
        raise ValueError("Changed model")
    _, base, table, *_ = b.frozen()
    x = panel()
    b.archived(x, base)
    logs = (
        pd.concat(
            [
                read(p / "diagnostics.csv")[["state", "key", "prompt_hash"]]
                for p in b.BASE
            ]
        )
        .drop_duplicates()
        .set_index(["state", "key"], verify_integrity=True)
    )
    blank = read(b.P / "prompts.csv").iloc[0]
    with local_imports():
        sys.path.insert(0, str(i.f.f.cf.CODE))
        left = list(i.f.f.cf.prompts(x, i.prior(b.T), model))
        right = list(i.f.f.cf.prompts(x, i.P / b.T, model))
    expected = [(s, k) for s in i.STATES for k in ["blank", *x.key]]
    if any([z[:2] for z in side] != expected for side in [left, right]):
        raise ValueError("Wrong prompt order")
    rows = []
    new = []
    for (s, k, p, text), (_, _, q, y) in zip(left, right, strict=True):
        if p != logs.at[(s, k), "prompt_hash"]:
            raise ValueError("Earlier prompt changed")
        if s != "generated":
            if p != q or y != text:
                raise ValueError("Changed control")
            continue
        rows.append(
            dict(key=k, prior=p, current=q, reused=k == "blank", **i.shifted(text, y))
        )
        if k == "blank":
            if blank.key != k or blank.current != q or blank.prior != p:
                raise ValueError("Different blank")
        else:
            new.append((k, q, y))
    if len({z["current"] for z in rows}) != 6 or len(new) != 5:
        raise ValueError("Unexpected panel")
    P.mkdir(exist_ok=True)
    publish(P / "prompts.csv", pd.DataFrame(rows), check)
    publish(P / "extra.csv", x, check)
    publish(REQUEST, proof(), check)
    print(D, len(new), "new questions, verified common blank", flush=True)
    return new, table


def evidence(v):
    return {
        "requests": stamp(REQUEST),
        "outputs": i.bf.data_hash(v),
        "calls": stamp(P / "diagnostics.csv"),
        "scores": stamp(P / "scores.csv"),
    }


def summarize(check=True):
    previous, base, table, raw, saved = b.frozen()
    prior = r.frozen()["scores"]
    x = panel()
    if json.loads(REQUEST.read_bytes()) != proof():
        raise ValueError("Inputs changed")
    pd.testing.assert_frame_equal(x, read(P / "extra.csv"))
    with np.load(P / "generated.npz", allow_pickle=False) as h:
        v = h["vectors"]
    calls = read(P / "diagnostics.csv")
    prompts = read(P / "prompts.csv")
    pd.testing.assert_frame_equal(
        calls[["key", "current"]], prompts[["key", "current"]]
    )
    if not calls.repeated.all():
        raise ValueError("Unverified predictions")
    i.f.verify(v, calls, ["blank", *x.key], table)
    np.testing.assert_array_equal(saved[0], v[0])
    old = b.archived(x, base)
    for s in i.STATES:
        np.testing.assert_array_equal(old[s][0], raw[s][0])
    joined = pd.concat([previous, x], ignore_index=True)
    keys = ["blank", *joined.key]
    data = r.r.crossed(
        keys,
        base,
        table,
        {s: np.concatenate([raw[s], old[s][1:]]) for s in i.STATES},
        np.concatenate([saved, v[1:].astype(float)]),
    )
    out = pd.DataFrame(
        {"drug": joined.name.str.removesuffix(" anhydrous"), "key": joined.key}
    )
    for arm in STATES:
        out[arm] = data[arm, "balanced"]
        recorded = prior[prior.arm.eq(arm) & prior.method.eq("balanced")].set_index(
            "parent", verify_integrity=True
        )
        np.testing.assert_allclose(
            recorded.loc[previous.key, "score"],
            out[arm].iloc[: len(previous)],
            rtol=0,
            atol=r.r.EPS,
        )
    if not out.drug.is_unique or not np.isfinite(out[list(STATES)]).all().all():
        raise ValueError("Missing molecule")
    publish(P / "scores.csv", out, check)
    publish(LOCK, evidence(v), check)
    return out


@torch.inference_mode()
def run(model, device, check):
    tasks, table = prepare(model, True)
    tok, net, env = i.bf.load(model, device)
    if env != i.ENV:
        raise ValueError("Environment")
    pd.testing.assert_frame_equal(
        read(HERE / "multi/tokens.csv.gz"), i.mi.tokens(tok, model)
    )
    vocab = i.bf.sign_vocab(tok, list(table.index), tasks[0][-1])
    with np.load(b.P / "generated.npz", allow_pickle=False) as h:
        vectors = [h["vectors"][0]]
    stats = [read(b.P / "diagnostics.csv").iloc[0].to_dict()]
    for k, q, text in tasks:
        v, row = i.repeat(net, tok, text, vocab, device, q, None)
        stats.append(dict(key=k, current=q, repeated=True, **row))
        vectors.append(v)
        print(D, k, len(stats) - 1, "/", len(tasks), flush=True)
    block = np.stack(vectors)
    if check:
        with np.load(P / "generated.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["vectors"], block)
    else:
        np.savez_compressed(P / "generated.npz", vectors=block)
    publish(P / "diagnostics.csv", pd.DataFrame(stats), check)
    summarize(check)
    summarize(True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.model:
        if not args.wheel:
            cli.error("Pass --wheel")
        i.u.fit.setup(args.wheel)
        if args.prepare:
            prepare(args.model, args.check)
        else:
            run(args.model, args.device, args.check)
    else:
        print(D, len(summarize()), "verified balanced scores")
