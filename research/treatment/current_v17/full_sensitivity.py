"""Assess how repetition and the two blank prompts affect the saved rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from iteration_scope import local_imports, require_local

with local_imports():
    import full_rank as r
    from full_rank import HERE, SEEDS, STATES, D, P, f, publish, read, stamp
require_local(r, f)
F = P / "checks"
FILES = ["duplicates.csv", "draws.csv.gz", "ranks.csv.gz", "stability.csv"]
STAMP = F / "lock.json"
CUTS = {"decoded": f.MAX, "short": f.SHORT}
METHODS = [
    "original",
    "first",
    "consistent",
    "blank1",
    "blank2",
    "no_blank",
    "empty_zero",
]


@torch.inference_mode()
def remove_repeats(raw, base, net, ix):
    up, down, _ = f.split_words(raw, base.index)
    result = []
    conflict = set(up) & set(down)
    for exclude in (set(), conflict):
        kept = [
            sign + g
            for sign, genes in [("+", up), ("-", down)]
            for g in dict.fromkeys(genes)
            if g not in exclude
        ]
        delta, n, u = f.score.decode(
            {"text": " ".join(kept), "truncated": False}, base, net
        )
        if n != len(kept) or u != (
            len(kept) - len(conflict) if not exclude else len(kept)
        ):
            raise ValueError("Gene set mismatch")
        if not np.isfinite(delta).all():
            raise ValueError("Invalid filtered value")
        result.append(delta[ix].astype(np.float32))
    return result


def reduce_all(model, keys, values):
    torch.set_num_threads(1)
    panel, conf, hashes, stops = f.inf.frozen(model)
    tok, net, profiles, _ = f.engine(model, stops)
    if list(panel.key) != keys[2:]:
        raise ValueError("Different drug set")
    rows = []
    for state in STATES:
        base, ix = profiles[state]
        table = values[state]
        for cut in CUTS:
            for flag in ["first", "consistent"]:
                table[cut + "_" + flag] = np.zeros_like(table[cut])
        for i, seed in enumerate(SEEDS):
            used = set()
            for file, meta in f.inf.per_seed(
                state, seed, list(panel.key), conf, hashes, stops
            ):
                ids = f.inf.load_batch(file, meta)
                for key, t in zip(meta["rows"], ids, strict=True):
                    if key in used:
                        raise ValueError("Repeated draw")
                    used.add(key)
                    pos = keys.index(key)
                    for name, limit in CUTS.items():
                        raw = f.view(t, stops, tok, limit)
                        keep, clean = remove_repeats(raw, base, net, ix)
                        table[name + "_first"][i, pos] = keep
                        table[name + "_consistent"][i, pos] = clean
                        orig = table[name][i, pos]
                        a, b, c = [
                            int(np.count_nonzero(x)) for x in [orig, keep, clean]
                        ]
                        rows.append(
                            {
                                "state": state,
                                "seed": seed,
                                "key": key,
                                "cut": name,
                                "original": a,
                                "first": b,
                                "consistent": c,
                                "different": int(np.count_nonzero(orig != keep)),
                                "opposite": int(np.count_nonzero(keep != clean)),
                            }
                        )
            if used != set(keys):
                raise ValueError("Missing draw")
    return pd.DataFrame(rows)


def angle(x, axis):
    length = np.linalg.norm(x, axis=-1)
    if (
        not np.isfinite(length).all()
        or not np.isfinite(axis).all()
        or not np.isclose(np.linalg.norm(axis), 1)
    ):
        raise ValueError("Invalid direction")
    dot = x @ axis
    return np.divide(dot, length, out=np.zeros_like(dot), where=length > 0), length


def contrasts(array, axis, kind):
    raw = array.astype(float)
    drug = raw[:, 2:]
    blanks = raw[:, :2]
    base = blanks.mean(axis=1)
    if kind in ["blank1", "blank2"]:
        base = blanks[:, int(kind[-1]) - 1, :]
    elif kind == "no_blank":
        base = np.zeros_like(base)
    elif kind not in METHODS:
        raise ValueError("Unknown correction")
    missing = np.count_nonzero(drug, axis=-1) == 0
    diff = drug - base[:, None]
    score, norm = angle(diff, axis)
    placebo, blank_norm = angle(-base, axis)
    if kind == "empty_zero":
        score[missing] = 0.0
    margin = score - placebo[:, None]
    cleared = (diff @ axis) > np.abs((blanks[:, 0] - blanks[:, 1]) @ axis)[:, None]
    return {
        "score": score,
        "empty": missing,
        "zero": norm == 0,
        "no_drug": np.broadcast_to(placebo[:, None], score.shape),
        "no_drug_empty": np.broadcast_to(blank_norm[:, None] == 0, score.shape),
        "beats": margin > 0,
        "above_gap": cleared,
    }


def estimates(keys, tissue, values):
    details = []
    for state in STATES:
        view = values[state]
        w = tissue[state].to_numpy()
        axis = -w / np.linalg.norm(w)
        for cut in CUTS:
            expected = r.project(view[cut], w)
            for flag in METHODS:
                array = (
                    view[cut + "_" + flag]
                    if flag in ["first", "consistent"]
                    else view[cut]
                )
                scores = contrasts(array, axis, flag)
                if flag == "original":
                    np.testing.assert_allclose(
                        scores["score"], expected[0], atol=1e-12, rtol=0
                    )
                    scores["score"] = expected[0]
                    np.testing.assert_array_equal(scores["above_gap"], expected[-1])
                if flag == "empty_zero":
                    scores["score"] = np.where(scores["empty"], 0.0, expected[0])
                ns = len(keys) - 2
                details.append(
                    pd.DataFrame(
                        dict(
                            state=state,
                            cut=cut,
                            rule=flag,
                            seed=np.repeat(SEEDS, ns),
                            parent=np.tile(keys[2:], len(SEEDS)),
                            **{k: v.ravel() for k, v in scores.items()},
                        )
                    )
                )
    return pd.concat(details, ignore_index=True)


def rank(t, a, k):
    labels = a.set_index("parent", verify_integrity=True)
    med = t.groupby("parent").score.median().rename("score")
    q = labels[["drug", "trial"]].join(med).reset_index()
    order = r.prior.daily.ranking(q, "score")
    z = q.set_index("parent").loc[order].reset_index()
    z["rank"] = np.arange(1, len(z) + 1)
    z["picked"] = z["rank"] <= k
    return z


def sensitivity(draws):
    before = r.frozen()[0]
    invalid = set(draws.loc[draws.rule.eq("original") & draws["empty"], "parent"])
    results = []
    pair = []
    for panel in ["daily", "primary"]:
        t = before[before.panel == panel]
        for (state, cut), d in draws.groupby(["state", "cut"]):
            base = t[t.method == cut + "_" + state]
            k = int(base.picked.sum())
            for pool in ["all", "represented"]:
                a = base if pool == "all" else base[~base.parent.isin(invalid)]
                if pool != "all" and (len(a) <= k or len(a) == len(base)):
                    continue
                ref = rank(d[d.rule == "original"], a, k)
                if not ref.parent.equals(a.reset_index(drop=True).parent):
                    raise ValueError("Order changed")
                np.testing.assert_allclose(ref.score, a.score, atol=1e-12, rtol=0)
                for flag in METHODS:
                    q = rank(d[d.rule == flag], a, k)
                    p = q.set_index("parent").loc[ref.parent]
                    ok = ref.picked.to_numpy() & p.picked.to_numpy()
                    score = (
                        0.0
                        if p.score.nunique() == 1
                        else spearmanr(ref.score, p.score).statistic
                    )
                    info = {
                        "panel": panel,
                        "pool": pool,
                        "state": state,
                        "cut": cut,
                        "rule": flag,
                    }
                    pair.append(
                        dict(
                            **info,
                            n=len(q),
                            k=k,
                            shared=ok.sum(),
                            correlation=score if p.score.nunique() != 1 else None,
                            unique=int(p.score.nunique()),
                            max_shift=int(
                                np.abs(
                                    ref["rank"].to_numpy() - p["rank"].to_numpy()
                                ).max()
                            ),
                            picks="|".join(q.loc[q.picked, "drug"]),
                        )
                    )
                    results.append(q.assign(**info))
    return pd.concat(results, ignore_index=True), pd.DataFrame(pair)


def receipt():
    files = [
        HERE / "FULL_DECODER_CHECKS.md",
        HERE / "full_sensitivity.py",
        P / "lock.json",
        *[F / n for n in FILES],
    ]
    return {str(x.relative_to(HERE)): stamp(x) for x in files}


def frozen():
    r.frozen()
    if json.loads(STAMP.read_bytes()) != receipt():
        raise ValueError("Changed diagnostics")
    return [read(F / n) for n in FILES]


def run(model, check):
    keys, tissue, values = f.frozen()
    if model:
        stats = reduce_all(model, keys, values)
        draws = estimates(keys, tissue, values)
        ranks, table = sensitivity(draws)
        for target, frame in zip(FILES, [stats, draws, ranks, table], strict=True):
            publish(F / target, frame, check)
        publish(STAMP, receipt(), check)
    elif not check:
        raise ValueError("Provide the pinned model or --check")
    stats, draws, ranks, table = frozen()
    if not model:
        for target, frame in zip(FILES[2:], sensitivity(draws), strict=True):
            publish(F / target, frame, True)
    print(D, len(stats), len(table), int(stats.original.eq(0).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
