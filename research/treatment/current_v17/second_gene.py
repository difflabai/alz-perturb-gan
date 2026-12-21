"""Two-position, signed, uncached CellGemma inference on the two frozen drug lists."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

from iteration_scope import local_imports, require_local

with local_imports():
    import everyday_infer as f
    import multi_first as prior
    from context_data import publish
    from everyday_infer import HERE, OUT, bf, cd, mi, read, stamp
require_local(f, prior, bf, cd, mi)
P = HERE / "second_gene"
D = cd.D
STATES = ("reference", "direct", "projected", "generated")
WIDTH = 8
PANELS = {"copd": (25, 17, 27), "osteo": (4, 2, 4), "alz": (39, 15, 43)}
SHAPES = ("positive", "negative", "odd", "even", "first")
REFS = [
    "SECOND_GENE_PLAN.md",
    "second_gene.py",
    "everyday/forecast.json",
    "everyday/panel.csv",
    "multi/first/run.json",
    "multi/prompts.json",
    "multi/tokens.csv.gz",
    "multi/panel.json",
    "multi_first.py",
    "context_data.py",
]


def sources():
    old = sorted((HERE.parent / "trial_effects/draws").glob("*.json"))
    return {
        **{k: stamp(HERE / k) for k in REFS},
        **{str(p.relative_to(HERE.parent)): stamp(p) for p in old},
    }


def history():
    names = sorted((HERE.parent / "trial_effects/draws").glob("*.json"))
    rows = []
    for file in names:
        text = [r["text"].split() for r in json.loads(file.read_bytes())["rows"]]
        rows.append(
            {
                "file": file.name,
                "draws": len(text),
                "plus_minus": sum(
                    len(x) > 1 and x[0].startswith("+") and x[1].startswith("-")
                    for x in text
                ),
            }
        )
    a = pd.DataFrame(rows)
    if (
        a.draws.sum() != {"copd": 144, "osteo": 54, "alz": 135}[D]
        or a.plus_minus.sum() != a.draws.sum()
    ):
        raise ValueError("Earlier sign check changed")
    return a


def inputs():
    if (
        tuple(f.TISSUE) != STATES
        or bf.FAST != ["+", "-", " +", " -"]
        or cd.ARM != "v21-mixed"
    ):
        raise ValueError("Unexpected conditioning")
    scores = f.frozen()
    previous = prior.frozen()
    panels = read(OUT / "panel.csv")
    second = pd.DataFrame(json.loads((mi.OUT / "panel.json").read_bytes()))
    second.um = second.um.astype(float)
    cols = ["key", "name", "smiles", "um", "inchikey"]
    panel = pd.concat([panels[cols], second[cols]], ignore_index=True).drop_duplicates(
        ignore_index=True
    )
    if (
        (len(panels), len(second), len(panel)) != PANELS[D]
        or not panel.key.is_unique
        or not panel.inchikey.is_unique
        or not panel.um.eq(1).all()
        or not second.key.is_unique
    ):
        raise ValueError("Unmatched molecules")
    checks = {}
    hashes = {}
    for table, source, name in [
        (read(OUT / "probabilities.csv.gz"), scores, "everyday"),
        (read(mi.OUT / "prompts.csv"), previous, "more"),
    ]:
        for state in STATES:
            sub = table[table.state.eq(state)]
            for r, x in zip(sub.itertuples(), source[state], strict=True):
                key = state, r.key
                if key in hashes and hashes[key] != r.prompt_hash:
                    raise ValueError("Different prompt for the same drug")
                hashes[key] = r.prompt_hash
                checks.setdefault(key, {})[name] = x
    if len(hashes) != len(STATES) * (len(panel) + 1):
        raise ValueError("Missing input hashes")
    v = read(OUT / "probabilities.csv.gz")
    a = v[v.state.isin(STATES)]
    if (a.negative / a.covered).max() >= 0.000025:
        raise ValueError("First position sign check changed")
    return panel, read(mi.OUT / "tokens.csv.gz"), hashes, checks


def stratified(prob, n=WIDTH):
    if (
        prob.ndim != 1
        or not len(prob)
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.sum() <= 0
    ):
        raise ValueError("Invalid first-gene weights")
    order = np.argsort(-prob, kind="stable")
    cum = (prob[order] / prob.sum()).cumsum()
    return order[np.searchsorted(cum, (np.arange(n) + 0.5) / n, side="left")]


def normalized(x):
    if not np.isfinite(x).all() or x.min() < 0 or x.sum() <= 0:
        raise ValueError("Undefined distribution")
    return x / x.sum()


def combine(down, genes):
    if down.shape != (WIDTH,) or genes.shape[0] != WIDTH or genes.ndim != 2:
        raise ValueError("Different integration points")
    joint = down[:, None] * genes
    if (
        not np.isfinite(joint).all()
        or min(down.min(), genes.min()) < 0
        or max(down.max(), genes.sum(axis=1).max()) > 1.00001
    ):
        raise ValueError("Invalid branch mass")
    return [normalized(y.mean(axis=0)) for y in (joint, joint[::2], joint[1::2])]


def prob(logits, ids):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite model scores")
    p = torch.softmax(logits.float(), dim=-1)[:, ids].double().cpu().numpy()
    v = logits.double().cpu().numpy()
    q = np.exp(v[:, ids] - logsumexp(v, axis=1, keepdims=True))
    if (
        (p.sum(1) > 1.00001).any()
        or np.abs(p - q).max() > 1e-5
        or np.abs((p - q).sum(1)).max() > 0.01
    ):
        raise ValueError("Probability cross-check failed")
    return p


def predict(net, ids):
    return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]


def cosine(x, y):
    n = np.linalg.norm(x) * np.linalg.norm(y)
    if n <= 1e-14:
        raise ValueError("Empty vector")
    return float(x @ y / n)


def infer(net, tok, text, vocab, device):
    genes, signs, stop = vocab
    tokens = tok(text, add_special_tokens=False, return_tensors="pt").to(device)
    prefix = tokens.input_ids
    first = net(**tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
    paths = torch.cat(
        [prefix.expand(4, -1), torch.tensor(signs, device=device)[:, None]], 1
    )
    branch = predict(net, paths)
    value, stats = bf.paths(first, branch, *vocab)
    reference, mass = bf.reference(first, branch, vocab)
    if (
        np.abs(value - reference).max() > 1.0e-5
        or abs(stats["covered"] - mass) > 0.01
        or cosine(value, reference) < 0.97
    ):
        raise ValueError("First position check")
    head = prob(first[None], signs + stop)[0]
    p = prob(branch, genes)[0]
    pos = normalized(p)
    slots = stratified(pos)
    idx = np.asarray(genes)[slots].tolist()
    prefixes = []
    for j in idx:
        word = tok.convert_ids_to_tokens(j)
        target = prefix[0].tolist() + [signs[0], j, signs[3]]
        if tok.encode(text + "+" + word + " -", add_special_tokens=False) != target:
            raise ValueError("Token path mismatch for " + word)
        prefixes.append(target)
    tails = torch.tensor(prefixes, device=device)
    votes = []
    after = []
    for s in tails.split(4):
        votes.append(prob(predict(net, s[:, :-1]), signs + stop))
        after.append(prob(predict(net, s), genes))
    v = np.concatenate(votes)
    g = np.concatenate(after)
    minus = v[:, 3]
    neg, left, right = combine(minus, g)
    x = np.stack([pos, neg, left, right, value]).astype("float32")
    info = {
        **stats,
        "tokens": prefix.shape[1],
        "first_plus": head[0],
        "plus_covered": p.sum(),
        "midpoints": "|".join(map(str, idx)),
        "unique_points": len(set(idx)),
        "minus": minus.mean(),
        "minus_min": minus.min(),
        "minus_max": minus.max(),
        "other_negative": v[:, 1].mean(),
        "next_positive": v[:, ::2][:, :2].sum(1).mean(),
        "next_stop": v[:, 4:].sum(1).mean(),
        "down_covered": g.sum(1).mean(),
        "joint": np.mean(minus * g.sum(1)),
        "joint_min": np.min(minus * g.sum(1)),
        "minus_wins": int((minus > 0.5).sum()),
        "odd_even": cosine(left, right),
    }
    return x, info


def verify(v, stats, keys, tissue):
    if (
        list(stats.key) != keys
        or stats.key.duplicated().any()
        or v.shape != (len(keys), len(SHAPES), len(tissue))
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or v[:, :4].min() < 0
        or not np.allclose(v[:, :4].sum(2), 1, rtol=1e-6, atol=1e-6)
    ):
        raise ValueError("Changed prediction values or order")


def frozen():
    panel, tissue, hashes, checks = inputs()
    keys = ["blank", *panel.key]
    m = json.loads((P / "receipts.json").read_bytes())
    if (
        m["sources"] != sources()
        or m["stats"] != stamp(P / "diagnostics.csv")
        or m["old"] != stamp(P / "older.csv")
        or m["shapes"] != list(SHAPES)
    ):
        raise ValueError("Changed inference inputs")
    publish(P / "older.csv", history(), True)
    stats = read(P / "diagnostics.csv")
    values = {}
    if list(stats.state.unique()) != list(STATES) or len(stats) != len(hashes):
        raise ValueError("Incomplete predictions")
    for state in STATES:
        part = stats[stats.state.eq(state)]
        with np.load(P / (state + ".npz"), allow_pickle=False) as a:
            v = a["vectors"]
        verify(v, part, keys, tissue)
        if bf.data_hash(v) != m["values"][state]:
            raise ValueError("Different prediction bytes")
        for j, row in enumerate(part.itertuples()):
            k = state, row.key
            if hashes[k] != row.prompt_hash:
                raise ValueError("Changed prompt receipt")
            if "everyday" in checks[k]:
                np.testing.assert_array_equal(v[j, -1], checks[k]["everyday"])
        values[state] = v.astype(float)
    return keys, tissue, values


@torch.inference_mode()
def run(model, device, check, inspect=False):
    if model.name != bf.SNAPSHOT:
        raise ValueError("Unexpected model")
    panel, tissue, hashes, checks = inputs()
    mi.verify()
    prompts = list(f.cf.prompts(panel, cd.OUT, model))
    if len(prompts) != len(hashes) or {(s, k): h for s, k, h, _ in prompts} != hashes:
        raise ValueError("Prompt mismatch")
    history()
    print(D, len(prompts), len(tissue), flush=True)
    if inspect:
        return
    tok, net, env = bf.load(model, device)
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    all_stats = []
    digests = {}
    if not check:
        P.mkdir(exist_ok=True, parents=True)
    for state in STATES:
        data = []
        block = [r for r in prompts if r[0] == state]
        vocab = bf.sign_vocab(tok, tissue.gene.tolist(), block[0][3])
        for j, (tag, key, h, text) in enumerate(block):
            v, stats = infer(net, tok, text, vocab, device)
            if j < 2:
                confirm, repeat = infer(net, tok, text, vocab, device)
                np.testing.assert_array_equal(confirm, v)
                if stats != repeat:
                    raise ValueError("Non-repeating statistics")
            old = checks[tag, key]
            if "everyday" in old:
                np.testing.assert_array_equal(v[-1], old["everyday"])
            info = {}
            if "more" in old:
                target = old["more"].astype(float)
                info = {
                    "old_cosine": cosine(v[-1].astype(float), target),
                    "old_l1": float(np.sum(abs(v[-1] - target))),
                    "old_max": float(np.max(abs(v[-1] - target))),
                }
            all_stats.append(
                dict(state=tag, key=key, prompt_hash=h, repeated=j < 2, **stats, **info)
            )
            data.append(v)
            if j % 5 == 0:
                print(
                    D,
                    tag,
                    j,
                    key,
                    round(stats["minus"], 4),
                    round(stats["joint"], 4),
                    flush=True,
                )
        a = np.stack(data)
        verify(a, pd.DataFrame(all_stats[-len(block) :]), ["blank", *panel.key], tissue)
        digests[state] = bf.data_hash(a)
        file = P / (state + ".npz")
        if check:
            with np.load(file, allow_pickle=False) as existing:
                np.testing.assert_array_equal(a, existing["vectors"])
        else:
            np.savez_compressed(file, vectors=a)
    publish(P / "diagnostics.csv", pd.DataFrame(all_stats), check)
    publish(P / "older.csv", history(), check)
    publish(
        P / "receipts.json",
        {
            "sources": sources(),
            "old": stamp(P / "older.csv"),
            "stats": stamp(P / "diagnostics.csv"),
            "values": digests,
            "shapes": list(SHAPES),
            "environment": env,
        },
        check,
    )
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if a.model:
        run(**vars(a))
    elif a.check and not a.inspect:
        frozen()
    else:
        p.error("Provide the model path for inference or --check for local replay")
