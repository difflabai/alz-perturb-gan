"""Compare the decoder and simple signs at two cutoffs of the identical draws."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import generate
    import score

    import full_infer as inf
    from full_infer import (
        HERE,
        MAX,
        SEEDS,
        SHORT,
        STATES,
        D,
        P,
        bf,
        cd,
        mi,
        publish,
        read,
        stamp,
    )
require_local(inf)
SIZES = {"copd": 10, "osteo": 6, "alz": 5}
VIEWS = ("decoded", "short", "signs")
FILES = [
    "FULL_DECODER_CHECKS.md",
    "full_decode.py",
    "../score.py",
    "context_data.py",
    "iteration_scope.py",
]


def split_words(row, genes):
    words = row["text"].split()
    drop = bool(row["truncated"] and words and not row["text"][-1].isspace())
    if drop:
        words.pop()
    up, down = [], []
    invalid = 0
    for w in words:
        if len(w) < 2 or w[0] not in ("+", "-"):
            invalid += 1
            continue
        gene = w[1:].upper()
        if gene in genes:
            (up if w[0] == "+" else down).append(gene)
    n = len(up) + len(down)
    unique = len(set(up + down))
    return (
        up,
        down,
        {
            "words": len(words),
            "dropped": drop,
            "unusable": len(words) - n,
            "invalid": invalid,
            "up": len(up),
            "down": len(down),
            "usable": n,
            "unique": unique,
            "duplicates": n - unique,
            "opposed": len(set(up) & set(down)),
        },
    )


def view(ids, stops, tok, cap):
    n, cut = inf.split(ids[:cap], stops, cap)
    return {
        "text": tok.decode(ids[:n], skip_special_tokens=True),
        "tokens": n,
        "truncated": cut,
    }


@torch.inference_mode()
def transform(raw, baseline, net, ix):
    up, down, stats = split_words(raw, baseline.index)
    delta, n, unique = score.decode(raw, baseline, net)
    if (n, unique) != (stats["usable"], stats["unique"]) or not np.isfinite(
        delta
    ).all():
        raise ValueError("Decoder mismatch")
    signs = np.zeros(len(baseline), dtype=np.int8)
    for val, genes in [(1, up), (-1, down)]:
        indices = baseline.index.get_indexer(genes)
        if (indices < 0).any():
            raise ValueError("Missing gene")
        signs[indices] = val
    # decode returns float32 values scattered into a float64 zero vector.
    values = delta[ix].astype(np.float32)
    np.testing.assert_array_equal(values, delta[ix])
    return (
        values,
        signs[ix],
        dict(
            **stats,
            tokens=raw["tokens"],
            truncated=raw["truncated"],
            panel=int(np.count_nonzero(signs[ix])),
            nonzero=int(np.count_nonzero(values)),
            norm=float(np.linalg.norm(values.astype(float))),
        ),
    )


def compare(ids, stops, tok, baseline, net, ix):
    big, signs, full = transform(view(ids, stops, tok, MAX), baseline, net, ix)
    small, _, short = transform(view(ids, stops, tok, SHORT), baseline, net, ix)
    if not short["truncated"]:
        if short != full:
            raise ValueError("A short response changed")
        np.testing.assert_array_equal(big, small)
    now = big.astype(float)
    before = small.astype(float)
    length = full["norm"] * short["norm"]
    same = float(now @ before / length) if length else np.nan
    stats = {
        **full,
        **{"short_" + k: v for k, v in short.items()},
        "cosine": same,
        "extra_unique": full["unique"] - short["unique"],
        "additional": full["panel"] - short["panel"],
        "changed": int(np.count_nonzero(big != small)),
    }
    return (big, small, signs), stats


def engine(model, stops):
    for mod in [score, generate]:
        if stamp(Path(mod.__file__)) != stamp(HERE.parent / Path(mod.__file__).name):
            raise ValueError("Unexpected archived decoder or prompts")
    tok = bf.AutoTokenizer.from_pretrained(
        model, padding_side="left", local_files_only=True
    )
    if stops != [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]:
        raise ValueError("Different stop tokens")
    tissue = read(mi.OUT / "tokens.csv.gz")
    pd.testing.assert_frame_equal(tissue, mi.tokens(tok, model))
    profiles = {}
    for _, cfg, _, base in generate.batches(cd.OUT, model, panel=[], seeds=(61,)):
        state = cfg["profile"]
        ix = base.index.get_indexer(tissue.gene)
        if (ix < 0).any() or not tissue.gene.is_unique or not base.index.is_unique:
            raise ValueError("Missing or duplicated genes")
        profiles[state] = (base, ix)
    if not set(STATES).issubset(profiles):
        raise ValueError("Missing profile")
    return tok, score.decoder(model), profiles, tissue


def verify_draws():
    m = json.loads((P / "inference.json").read_bytes())
    settings = m["settings"]
    src = settings["source"]
    if (
        src["model"] != cd.REVISION
        or settings["size"] != SIZES[D]
        or settings["temperature"] != 0.7
        or settings["limit"] != 8192
        or src["files"] != {k: stamp(HERE / k) for k in inf.FILES}
        or set(src["weights"]) != set(inf.MODEL_FILES)
        or len(set(m["stops"])) != 2
    ):
        raise ValueError("Different inference settings")
    keys = list(read(inf.OUT / "panel.csv").key)
    for x in json.loads((mi.OUT / "panel.json").read_bytes()):
        if x["key"] not in keys:
            keys.append(x["key"])
    if len(keys) != inf.COUNTS[D] or len(set(keys)) != len(keys):
        raise ValueError("Different panel")
    hashes = {}
    for path in [mi.OUT / "prompts.csv", inf.OUT / "probabilities.csv.gz"]:
        for r in read(path).itertuples():
            if (
                r.state in STATES
                and hashes.setdefault((r.state, r.key), r.prompt_hash) != r.prompt_hash
            ):
                raise ValueError("Different prompt")
    files = {}
    for state in STATES:
        for seed in SEEDS:
            for path, meta in inf.per_seed(
                state, seed, keys, settings, hashes, m["stops"]
            ):
                inf.load_batch(path, meta)
                files[path.name] = stamp(path)
    if files != m["files"] or set(files) != {
        x.name for x in (P / "draws").glob("*.npz")
    }:
        raise ValueError("Unexpected samples")
    return ["blank1", "blank2", *keys]


def source():
    return {
        **{k: stamp(HERE / k) for k in FILES},
        "inference": stamp(P / "inference.json"),
        "rows": stamp(P / "responses.csv"),
    }


def frozen():
    keys = verify_draws()
    tissue = read(mi.OUT / "tokens.csv.gz")
    m = json.loads((P / "decoded.json").read_bytes())
    rows = read(P / "responses.csv")
    expected = [
        (state, seed, key) for state in STATES for seed in SEEDS for key in keys
    ]
    if (
        m["keys"] != keys
        or m["source"] != source()
        or list(zip(rows.state, rows.seed, rows.key, strict=True)) != expected
        or set(m["states"]) != set(STATES)
        or not rows.panel.ge(0).all()
        or not rows.short_panel.ge(0).all()
        or not rows.usable.eq(rows.duplicates + rows.unique).all()
        or not rows.words.eq(rows.unusable + rows.usable).all()
    ):
        raise ValueError("Missing responses or metadata")
    values = {}
    for state in STATES:
        with np.load(P / (state + ".npz"), allow_pickle=False) as z:
            if set(z.files) != set(VIEWS):
                raise ValueError("Wrong representation")
            v = {name: z[name] for name in VIEWS}
        for name, a in v.items():
            dtype = np.int8 if name == "signs" else np.float32
            if (
                a.dtype != dtype
                or a.shape != (len(SEEDS), len(keys), len(tissue))
                or not np.isfinite(a).all()
                or bf.data_hash(a) != m["states"][state][name]
            ):
                raise ValueError("Residual mismatch")
        if not np.isin(v["signs"], [-1, 0, 1]).all():
            raise ValueError("Invalid signs")
        stats = rows[rows.state.eq(state)]
        np.testing.assert_array_equal(
            np.count_nonzero(v["signs"], axis=-1).ravel(), stats.panel
        )
        for key, col in [("decoded", "nonzero"), ("short", "short_nonzero")]:
            np.testing.assert_array_equal(
                np.count_nonzero(v[key], axis=-1).ravel(), stats[col]
            )
        np.testing.assert_array_equal(
            stats.cosine.eq(""), (stats.nonzero == 0) | (stats.short_nonzero == 0)
        )
        values[state] = v
    return keys, tissue, values


def run(model, check):
    torch.set_num_threads(1)
    panel, conf, hashes, stops = inf.frozen(model)
    tok, net, profiles, tissue = engine(model, stops)
    keys = verify_draws()
    if keys != ["blank1", "blank2", *panel.key]:
        raise ValueError("Panel order changed")
    states = {}
    details = []
    for state in STATES:
        base, ix = profiles[state]
        values = {}
        for seed in SEEDS:
            for dest, meta in inf.per_seed(
                state, seed, list(panel.key), conf, hashes, stops
            ):
                data = inf.load_batch(dest, meta)
                for k, (key, ids) in enumerate(zip(meta["rows"], data, strict=True)):
                    vectors, stats = compare(ids, stops, tok, base, net, ix)
                    if (seed, key) in values:
                        raise ValueError("Repeated response")
                    values[seed, key] = (
                        vectors,
                        dict(
                            state=state,
                            seed=seed,
                            key=key,
                            batch=dest.name,
                            position=k,
                            **stats,
                        ),
                    )
        ordered = [values[s, k] for s in SEEDS for k in keys]
        details.extend(t[1] for t in ordered)
        arrays = {
            name: np.stack([u[j] for u, _ in ordered]).reshape(
                len(SEEDS), len(keys), len(tissue)
            )
            for j, name in enumerate(VIEWS)
        }
        states[state] = {name: bf.data_hash(a) for name, a in arrays.items()}
        path = P / (state + ".npz")
        if check:
            with np.load(path, allow_pickle=False) as saved:
                for name, a in arrays.items():
                    np.testing.assert_array_equal(saved[name], a)
        else:
            np.savez_compressed(path, **arrays)
    rows = pd.DataFrame(details)
    publish(P / "responses.csv", rows, check)
    publish(
        P / "decoded.json", {"states": states, "keys": keys, "source": source()}, check
    )
    frozen()
    print(D, len(rows), rows.truncated.sum(), rows.short_truncated.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.model:
        run(a.model, a.check)
    elif a.check:
        frozen()
    else:
        p.error("Supply the pinned model or --check to verify the archive")
