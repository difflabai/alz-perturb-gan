"""Freeze longer decoded lists, identical short prefixes, signs and seed controls."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from iteration_scope import local_imports, require_local

with local_imports():
    import full_decode as f
    from full_decode import HERE, SEEDS, STATES, VIEWS, D, P, publish, read, stamp
with local_imports():
    import second_gene_rank as prior
require_local(f, prior, prior.daily)
MAIN = "decoded_generated"
RULES = {"decoded": "8,192 tokens", "short": "1,024 tokens", "signs": "Signed presence"}
ROUNDS = {
    k: HERE.parents[1] / "rounds" / ("2026-12-21-decoder-" + k) for k in prior.TODAY
}
FILES = ["scores.csv", "methods.csv", "ranks.csv", "draw_scores.csv", "stability.csv"]


def project(v, w):
    if (
        v.ndim != 3
        or v.shape[0] != len(SEEDS)
        or v.shape[1] <= 2
        or v.shape[2] != len(w)
    ):
        raise ValueError("Inconsistent arrays")
    if (
        not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or np.linalg.norm(w) < 1e-12
    ):
        raise ValueError("Empty tissue difference")
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    blanks = v[:, :2]
    delta = v[:, 2:] - blanks.mean(1, keepdims=True)
    axes = -w / np.linalg.norm(w)
    single = np.array([prior.daily.cosine(a, w) for a in delta])
    mean = prior.daily.cosine(delta.mean(0), w)
    proj = delta @ axes
    gap = np.abs((blanks[:, 0] - blanks[:, 1]) @ axes)
    clears = proj > gap[:, None]
    return single, np.median(single, axis=0), mean, proj, gap, clears


def scores(keys, tissue, profiles):
    if (
        keys[:2] != ["blank1", "blank2"]
        or len(set(keys)) != len(keys)
        or set(profiles) != set(STATES)
        or set(STATES) != set(prior.TISSUE)
        or set(RULES) != set(VIEWS)
    ):
        raise ValueError("Unexpected panel")
    new = {}
    x = pd.DataFrame({"parent": keys[2:]})
    records = []
    for state in STATES:
        for name, title in RULES.items():
            raw, median, average, proj, gap, passed = project(
                profiles[state][name], tissue[state].to_numpy()
            )
            col = name + "_" + state
            title += " · " + prior.TISSUE[state]
            new[col] = title
            x[col] = median
            x[col + "_mean"] = average
            new[col + "_mean"] = title + " · Mean vector"
            for j, seed in enumerate(SEEDS):
                x[col + "_" + str(seed)] = raw[j]
                new[col + "_" + str(seed)] = title + f" · Seed {seed}"
                records.append(
                    pd.DataFrame(
                        {
                            "state": state,
                            "representation": name,
                            "seed": seed,
                            "parent": keys[2:],
                            "score": raw[j],
                            "projection": proj[j],
                            "gap": gap[j],
                            "clears": passed[j],
                            "clear_count": passed.sum(0),
                        }
                    )
                )
    return x, new, pd.concat(records, ignore_index=True)


def agreement(a, panel, k):
    records = []
    for state in STATES:
        for name in RULES:
            base = name + "_" + state
            runs = [base + "_" + str(j) for j in SEEDS]
            comparisons = [*itertools.combinations(runs, 2), (base, base + "_mean")]
            if name == "decoded":
                comparisons.extend(
                    [
                        (base, key + "_" + state)
                        for key in ("signs", "short", "gene", "balanced")
                    ]
                )
            for left, right in comparisons:
                b = a[a.method == left].set_index("parent", verify_integrity=True)
                c = (
                    a[a.method == right]
                    .set_index("parent", verify_integrity=True)
                    .loc[b.index]
                )
                if (
                    not len(b)
                    or not b.trial.equals(c.trial)
                    or b.picked.sum() != k
                    or c.picked.sum() != k
                ):
                    raise ValueError("Unmatched rankings")
                rho = spearmanr(b.score, c.score).statistic
                records.append(
                    {
                        "panel": panel,
                        "state": state,
                        "representation": name,
                        "left": left,
                        "right": right,
                        "n": len(b),
                        "shared": int((b.picked & c.picked).sum()),
                        "k": k,
                        "spearman": rho,
                        "ordered_rho": spearmanr(b["rank"], c["rank"]).statistic,
                        "entered": "|".join(c.loc[c.picked & ~b.picked, "drug"]),
                        "left_list": "|".join(b.loc[b.picked & ~c.picked, "drug"]),
                    }
                )
    return pd.DataFrame(records)


def receipt():
    files = [
        HERE / "FULL_DECODER_PLAN.md",
        HERE / "full_rank.py",
        prior.P / "lock.json",
        P / "decoded.json",
        *(P / n for n in FILES),
    ]
    files.extend(
        path / file for path in ROUNDS.values() for file in ("round.json", "picks.json")
    )
    return {str(path.relative_to(HERE.parents[1])): stamp(path) for path in files}


def frozen():
    prior.frozen()
    if json.loads((P / "lock.json").read_bytes()) != receipt():
        raise ValueError("Rankings changed")
    return read(P / "ranks.csv"), read(P / "methods.csv")


def run(check):
    old, base = prior.frozen()
    x, new, details = scores(*f.frozen())
    ranks = []
    methods = []
    stability = []
    publish(P / "scores.csv", x, check)
    publish(P / "draw_scores.csv", details, check)
    for i, (panel, where) in enumerate(ROUNDS.items()):
        b = base[base.panel.eq(panel)].copy()
        before = old[old.panel.eq(panel)]
        k = int(b.k.iloc[0])
        t = before[before.method.eq(prior.MAIN)][["parent", "trial", "drug"]].merge(
            x, on="parent", validate="1:1"
        )
        if len(t) != prior.NPANEL[i] or not b.k.eq(k).all():
            raise ValueError("Wrong drug list")
        a, labels, picks = prior.rank_panel(t, panel, new, k)
        previous = json.loads((prior.ROUNDS[panel] / "picks.json").read_bytes())
        if (
            set(previous) != set(b.name)
            or set(previous) & set(picks)
            or set(b.method) & set(labels.method)
        ):
            raise ValueError("Conflicting methods")
        for rule in b.itertuples():
            subset = before[before.method.eq(rule.method)]
            if previous[rule.name] != subset.loc[subset.picked, "parent"].tolist():
                raise ValueError("Different previous picks")
        b["primary"] = False
        b["source"] = "prior"
        labels["primary"] = labels.method.eq(MAIN)
        labels["source"] = "sampled"
        scores_here = pd.concat([before, a], ignore_index=True)
        ranks.append(scores_here)
        methods.extend([b, labels])
        stability.append(agreement(scores_here, panel, k))
        desc = json.loads((prior.TODAY[panel] / "round.json").read_bytes())
        desc.update(
            title="Longer responses · " + desc["title"],
            source="research/treatment/current_v17/FULL_DECODER_PLAN.md",
            design="Retrospective comparison on known outcomes with frozen daily and primary panels. Do not combine panels.",
        )
        publish(where / "picks.json", previous | picks, check)
        publish(where / "round.json", desc, check)
        print(D, panel, len(t), len(previous) + len(picks), k)
    publish(P / "ranks.csv", pd.concat(ranks, ignore_index=True), check)
    publish(P / "methods.csv", pd.concat(methods, ignore_index=True), check)
    publish(P / "stability.csv", pd.concat(stability, ignore_index=True), check)
    publish(P / "lock.json", receipt(), check)
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
