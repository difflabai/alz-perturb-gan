"""Order the frozen compounds without loading any trial outcomes."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import second_gene as f
    from second_gene import HERE, OUT, D, P, publish, read, stamp
with local_imports():
    import everyday_rank as daily
    import multi_rank as primary
require_local(f, daily, primary)

TODAY = {"daily": daily.manifest("structure"), "primary": primary.ROUNDS[1]}
ROUNDS = {k: HERE.parents[1] / "rounds" / ("2026-12-20-second-" + k) for k in TODAY}
TISSUE = {"generated": "ParticleGAN", "direct": "Measured", "projected": "Compressed"}
RULES = {
    "balanced": "Both signs",
    "positive": "Positive only",
    "negative": "Negative only",
    "odd": "Odd points",
    "even": "Even points",
    "adjusted": "Subtract reference",
    "uncached": "First gene replay",
}
MAIN = "balanced_generated"
REFERENCE = "gene_generated"
NPANEL = f.PANELS[D]


def by_position(v):
    if v.ndim != 3 or v.shape[1] != len(f.SHAPES) or len(v) < 2:
        raise ValueError("Wrong position shape")
    p, n, o, e, first = v.transpose(1, 0, 2)
    if (
        not np.isfinite(v).all()
        or np.min(v[:, :4]) < 0
        or not np.allclose(v[:, :4].sum(2), 1)
    ):
        raise ValueError("Expected normalized distributions")
    parts = {
        "positive": p,
        "negative": -n,
        "odd": p - o,
        "even": p - e,
        "balanced": p - n,
        "uncached": first,
    }
    return {k: a[1:] - a[0] for k, a in parts.items()}


def scores(keys, tissue, values):
    if (
        keys[0] != "blank"
        or len(set(keys)) != len(keys)
        or set(values) != set(f.STATES)
    ):
        raise ValueError("Unexpected prompt list")
    z = {name: by_position(v) for name, v in values.items()}
    out = pd.DataFrame({"parent": keys[1:]})
    for state in TISSUE:
        g = tissue[state].to_numpy(dtype=float)
        trial = z[state]
        trial["adjusted"] = trial["balanced"] - z["reference"]["balanced"]
        for rule in RULES:
            m = trial[rule]
            if m.shape != (len(out), len(g)):
                raise ValueError("Unmatched molecules or genes")
            out[rule + "_" + state] = daily.cosine(m, g)
    return out


def rank_panel(t, panel, names, k):
    if (
        not (1 <= k < len(t))
        or len(names) != len(set(names.values()))
        or not t.trial.is_unique
    ):
        raise ValueError("Invalid panel")
    labels = []
    scores = []
    picks = {}
    for key, title in names.items():
        order = daily.ranking(t, key)
        picks[title] = order[:k]
        a = t.set_index("parent").loc[order, ["trial", "drug"]].reset_index()
        a.insert(0, "method", key)
        a.insert(0, "panel", panel)
        a["rank"] = np.arange(len(a)) + 1
        a["score"] = t.set_index("parent").loc[order, key].values
        a["picked"] = a["rank"] <= k
        scores.append(a)
        labels.append(
            {
                "panel": panel,
                "method": key,
                "name": title,
                "k": k,
                "source": "prior" if key.split("_")[0] not in RULES else "new",
                "primary": key == MAIN,
            }
        )
    return pd.concat(scores, ignore_index=True), pd.DataFrame(labels), picks


def check_original():
    if (
        json.loads((OUT / "lock.json").read_bytes()) != daily.receipt()
        or json.loads((primary.OUT / "lock.json").read_bytes()) != primary.receipt()
    ):
        raise ValueError("Earlier study picks changed")
    old = read(OUT / "methods.csv")
    titles = dict(
        old.loc[old.panel.eq("structure"), ["method", "name"]].itertuples(
            index=False, name=None
        )
    )
    a = read(OUT / "scores.csv")
    b = read(primary.OUT / "molecules.csv").rename(columns={"name": "drug"})
    return {
        "daily": (a, titles, min(len(a) // 2, 4)),
        "primary": (b, primary.BASE | primary.SCORES, min(len(b) // 2, 4)),
    }


def receipt():
    files = [
        HERE / "SECOND_GENE_PLAN.md",
        HERE / "second_gene_rank.py",
        OUT / "lock.json",
        primary.OUT / "lock.json",
        P / "receipts.json",
        P / "ranks.csv",
        P / "methods.csv",
    ]
    files.extend(
        path / file for path in ROUNDS.values() for file in ("round.json", "picks.json")
    )
    return {str(path.relative_to(HERE.parents[1])): stamp(path) for path in files}


def frozen():
    if json.loads((P / "lock.json").read_bytes()) != receipt():
        raise ValueError("Rank files changed")
    return read(P / "ranks.csv"), read(P / "methods.csv")


def run(check):
    controls = check_original()
    model = scores(*f.frozen())
    ranks = []
    methods = []
    new = {
        key + "_" + st: name + " · " + s
        for key, name in RULES.items()
        for st, s in TISSUE.items()
    }
    for i, (panel, (data, prior, k)) in enumerate(controls.items()):
        t = data.merge(model, validate="1:1", on="parent")
        if len(t) != NPANEL[i] or len(prior | new) != len(prior) + len(new):
            raise ValueError("Choice set changed")
        if panel == "daily":
            for st in TISSUE:
                np.testing.assert_allclose(
                    t["uncached_" + st], t["gene_" + st], atol=1e-14, rtol=0
                )
        a, b, picks = rank_panel(t, panel, prior | new, k)
        old = json.loads((TODAY[panel] / "picks.json").read_bytes())
        if {s: picks[s] for s in prior.values()} != old:
            raise ValueError("Old ranking changed")
        if panel == "daily":
            before = read(OUT / "ranks.csv")
            before = before[before.panel.eq("structure")].assign(panel="daily")
            pd.testing.assert_frame_equal(
                a[a.method.isin(prior)][before.columns].reset_index(drop=True),
                before.reset_index(drop=True),
                check_exact=True,
            )
        ranks.append(a)
        methods.append(b)
        where = ROUNDS[panel]
        desc = json.loads((TODAY[panel] / "round.json").read_bytes())
        desc.update(
            source="research/treatment/current_v17/SECOND_GENE_PLAN.md",
            title="Second gene · " + desc["title"],
            design="Development comparison on previously observed trials with the same labels and budget. Do not combine panels.",
        )
        publish(where / "round.json", desc, check)
        publish(where / "picks.json", picks, check)
        print(D, panel, len(t), len(picks), k)
    publish(P / "ranks.csv", pd.concat(ranks, ignore_index=True), check)
    publish(P / "methods.csv", pd.concat(methods, ignore_index=True), check)
    publish(P / "lock.json", receipt(), check)
    frozen()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
