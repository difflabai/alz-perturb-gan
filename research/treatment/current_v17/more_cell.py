"""Extend the response predictions only for newly selected concentrations."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import repeat_cell as rc
from more_select import DOSE, HERE, OUT, SOURCE, D, cd, locked, put, read
from repeat_cell import cf, mf


def sources():
    fs = [
        SOURCE / "selection.json",
        HERE / "more_cell.py",
        OUT / "cell.json",
        HERE / "repeat_cell.py",
    ]
    return {str(f.relative_to(HERE)): cd.stamp(f) for f in fs}


def panel():
    t = locked().dropna(subset=["smiles"]).copy()
    if t.name.isna().any() or t.key.nunique() * 2 != len(t):
        raise ValueError("Incomplete drug")
    return t


def prompts(model):
    t = panel()
    z = t.rename(columns={"key": "drug", DOSE: "um"})
    z["key"] = z.tag
    raw = list(cf.prompts(z, cf.OUT, model))
    v = pd.DataFrame([row[:3] for row in raw], columns=["state", "tag", "prompt_hash"])
    p = t.set_index("tag").prior_tag
    v["prior_tag"] = v.tag.map(p)
    v.loc[v.tag == "blank", "prior_tag"] = "blank"
    m = read(OUT / "prompts.csv.gz").rename(
        columns={"prompt_hash": "previous", "tag": "prior_tag"}
    )
    match = v.merge(m, how="left", on=["state", "prior_tag"], validate="m:1")
    use = match.prior_tag.notna()
    if (
        not match.index.equals(v.index)
        or not match.loc[use, "prompt_hash"].eq(match.previous[use]).all()
        or match.loc[~use, "prompt_hash"].isin(m.previous).any()
        or not v.prompt_hash.is_unique
        or not v.groupby("tag").state.nunique().eq(4).all()
        or len(v) != 4 * (len(z) + 1)
    ):
        raise ValueError("Prompt misalignment")
    return v, [r[-1] for r in raw]


def combine(t, bank, base):
    out = base.reindex(t.prior_tag).copy()
    out.index = t.tag
    todo = t[t.prior_tag.isna()]
    if len(todo):
        if (
            bank.shape != (4, len(todo) + 1, base.shape[1])
            or not np.isfinite(bank).all()
        ):
            raise ValueError("Bad inference")
        out.loc[todo.tag] = np.mean(
            bank[:, 1:].astype(float) - bank[:, :1].astype(float), axis=0
        ).astype("float32")
    if not np.isfinite(out.to_numpy()).all() or not out.index.is_unique:
        raise ValueError("Missing result")
    return out


def publish(v, calls, bank, check):
    t = panel()
    base = rc.vectors()
    m = json.loads((OUT / "cell.json").read_text())
    q = (
        v[v.prior_tag.isna() | v.tag.eq("blank")]
        if t.prior_tag.isna().any()
        else v.iloc[:0]
    )
    if not calls.prompt_hash.tolist() == q.prompt_hash.tolist():
        raise ValueError("Missing prompt")
    if len(calls):
        if not calls.vector.tolist() == [
            mf.raw_array(x) for x in bank.reshape(-1, bank.shape[-1])
        ]:
            raise ValueError("Wrong vectors")
        ref = read(OUT / "calls.csv.gz")
        if (
            calls[calls.tag == "blank"].vector.tolist()
            != ref[ref.tag == "blank"].vector.tolist()
        ):
            raise ValueError("Changed controls")
        scored = calls.dropna(subset=["direct_cosine"])
        if (
            len(scored) < 4
            or not scored.direct_cosine.gt(0.97).all()
            or not (scored.direct_mass - scored.covered).abs().le(0.01).all()
        ):
            raise ValueError("Different path")
    elif bank.size:
        raise ValueError("Unexpected vectors")
    signed = combine(t, bank, base)
    temp = io.BytesIO()
    np.savez_compressed(
        temp,
        raw=bank,
        values=signed.to_numpy().astype("float32"),
        genes=base.columns.to_numpy().astype(str),
        tags=t.tag.to_numpy().astype(str),
    )
    put("calls.csv", calls, check)
    put("signed.npz", temp.getvalue(), check)
    put(
        "cell.json",
        {
            "inputs": sources(),
            "system": m["system"],
            "outputs": {
                f: cd.stamp(SOURCE / f)
                for f in ["calls.csv", "signed.npz", "prompts.csv.gz"]
            },
        },
        check,
    )
    print(
        D,
        "reused",
        int(t.prior_tag.notna().sum()),
        "additional",
        int(t.prior_tag.isna().sum()),
        "shape",
        signed.shape,
        flush=True,
    )


def frozen():
    m = json.loads((SOURCE / "cell.json").read_text())
    if m["inputs"] != sources() or any(
        cd.stamp(SOURCE / k) != v for k, v in m["outputs"].items()
    ):
        raise ValueError("Inference changed")
    with np.load(SOURCE / "signed.npz", allow_pickle=False) as f:
        return pd.DataFrame(f["values"], index=f["tags"], columns=f["genes"])


@torch.inference_mode()
def run(model, cache, device, check, prepare):
    v, s = prompts(model)
    put("prompts.csv.gz", v, check)
    extra = int(v.prior_tag.isna().sum())
    print(D, extra, "new drug prompts", flush=True)
    if prepare:
        return
    if cache is None and check:
        frozen()
        calls = read(SOURCE / "calls.csv")
        with np.load(SOURCE / "signed.npz", allow_pickle=False) as f:
            bank = f["raw"]
        publish(v, calls, bank, True)
        return
    if not extra:
        calls = read(OUT / "calls.csv.gz").iloc[:0]
        publish(v, calls, np.empty((0,), dtype="float32"), check)
        return
    if cache is None:
        raise ValueError("Supply separate cache for inference")
    base = rc.vectors()
    meta = json.loads((OUT / "cell.json").read_text())
    tok, net, env = mf.load(model, device)
    vocab = mf.sign_vocab(tok, base.columns, s[0])
    genes = read(HERE / "multi/tokens.csv.gz").set_index("gene").loc[base.columns]
    np.testing.assert_array_equal(vocab[0], genes.token.to_numpy())
    if env != meta["system"] or vocab[1] != meta["signs"] or vocab[2] != meta["stop"]:
        raise ValueError("Model mismatch")
    mf.initialize(cache, {"system": env, "inputs": sources()})
    measures = []
    all_vectors = []
    for i, r in v[v.prior_tag.isna() | v.tag.eq("blank")].iterrows():
        path = cache / (r.prompt_hash + ".npz")
        valid = r.tag == "blank" or len(measures) % 19 == 1
        if not path.exists():
            x, stats = mf.infer(net, tok, s[i], vocab, device, valid)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(
                    f, x=x, stats=json.dumps(stats), tag=r.tag, digest=r.prompt_hash
                )
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as f:
            x = f["x"]
            stats = json.loads(str(f["stats"]))
            if (
                str(f["tag"]) != r.tag
                or str(f["digest"]) != r.prompt_hash
                or ("direct_cosine" in stats) != valid
            ):
                raise ValueError("Stale result")
        measures.append({**r.to_dict(), **stats, "vector": mf.raw_array(x)})
        all_vectors.append(x)
        if len(measures) % 32 == 0:
            print(D, len(measures), extra + 4, flush=True)
    publish(
        v,
        pd.DataFrame(measures),
        np.stack(all_vectors).reshape(4, extra // 4 + 1, len(base.columns)),
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--device", default="cuda:0")
    run(**vars(p.parse_args()))
