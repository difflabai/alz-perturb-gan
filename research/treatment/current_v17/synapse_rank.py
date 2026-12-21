"""Lock the same-size rankings without loading either independent outcome table."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import second_gene_rank as r
    import synapse_chem as chem
    import synapse_infer as inf
    from synapse_panel import BAS, EXCEPTIONS, GREE, HERE, ROOT, P, publish, read, stamp
require_local(chem, inf, r)

K = 5
DATA = {
    "Bassil": "Structure of neurons with and without microglia",
    "Greenberg": "Three measures in a separate disease model",
}
ENDPOINTS = {
    BAS: "Dendrites and synapses both protected at 12.5 µM with no adverse axon or available neuron signal, in both cultures.",
    GREE: "Day-30 cell markers and impedance in Sanfilippo syndrome type A. Each score must be at least 0.25 and positive in each half.",
}
ROUNDS = {
    s: ROOT / "research/rounds" / ("2026-12-21-synapse-" + s.lower()) for s in DATA
}
CHECK = P / "lock.json"
METHODS = {
    "weight": "Lower molecular weight",
    "network": "Tau and ATP network",
    "tau_near": "Tau and ATP neighbors",
    "amyloid_near": "Amyloid and survival neighbors",
    "chemistry": "Chemistry alone",
}
for k, name in r.TISSUE.items():
    for rule, how in [("balanced", "CellGemma"), ("adjusted", "Reference removed")]:
        METHODS[rule + "_" + k] = name + " · " + how
        METHODS["mix_" + rule + "_" + k] = "Chemistry + " + name + " · " + how
MAIN = "mix_balanced_generated"
BASE = [
    "chemistry",
    "mix_balanced_direct",
    "mix_balanced_projected",
    "balanced_generated",
    "network",
]
FILES = [P / n for n in ["signals.csv", "orders.csv.gz", "methods.csv"]]
INPUTS = [
    HERE / "SYNAPSE_PLAN.md",
    HERE / "synapse_rank.py",
    chem.CHECK,
    inf.RECEIPT,
    HERE / "second_gene_rank.py",
    HERE / "everyday_rank.py",
]


def ranking(t, method, k=K):
    if (
        not t.key.is_unique
        or not t.inchikey.is_unique
        or not (1 <= k < len(t))
        or not np.isfinite(t[method]).all()
    ):
        raise ValueError("Bad rank inputs")
    q = t.sort_values([method, "inchikey"], ascending=[False, True])
    score = q[method]
    low = score.rank(method="min", ascending=False)
    high = score.rank(method="max", ascending=False)
    weight = ((k - low + 1) / (high - low + 1)).clip(0, 1)
    if abs(weight.sum() - k) > 1e-10:
        raise ValueError("Tie weights")
    return pd.DataFrame(
        {
            "key": q.key,
            "name": q["name"],
            "family": q.family,
            "inchikey": q.inchikey,
            "score": score,
            "method": method,
            "rank": np.arange(1, len(q) + 1),
            "picked": np.arange(len(q)) < k,
            "share": weight,
        }
    ).reset_index(drop=True)


def combine(panel, chemistry, model):
    base = panel[["key", "name", "weight", "inchikey"]].copy()
    base["weight"] = -base.weight
    other = chemistry.pivot(
        index=["key", "family"], columns="method", values="score"
    ).reset_index()
    x = base.merge(other, on="key", validate="1:1").merge(
        model, on="key", validate="1:1"
    )
    if len(x) != len(panel):
        raise ValueError("Unequal candidates")

    # Keep marginal percentile ranks exact even at a boundary tie. Sums and means give the same order.
    def half(key):
        return x[key].rank(method="average")

    source = half("network") + half("amyloid_near")
    x["chemistry"] = source / (2 * len(x))
    for col in METHODS:
        if col.startswith("mix_"):
            x[col] = (source + half(col[4:])) / (3 * len(x))
    return x


def method_table():
    return pd.DataFrame(
        [{"method": m, "title": t, "primary": m == MAIN} for m, t in METHODS.items()]
    )


def orders(links, panel, features, values):
    planned = links[links.primary]
    records = []
    for source, part in planned.groupby("source"):
        views = {"all": part}
        if source == GREE:
            views["strict"] = part[~part.condition.isin(EXCEPTIONS)]
        for pool, v in views.items():
            subset = panel.set_index("key").loc[v.key].reset_index()
            if len(subset) != (52 if pool == "all" else 50):
                raise ValueError("Candidate list changed")
            for level in chem.SIZES:
                x = combine(subset, features[features.training == level], values)
                for method in METHODS:
                    q = ranking(x, method)
                    records.append(q.assign(source=source, training=level, pool=pool))
    return pd.concat(records, ignore_index=True)


def selections(t):
    panel = t[(t.pool == "all") & (t.training == "full") & t.picked]
    picks = {
        METHODS[m]: q.sort_values("rank").key.to_list()
        for m, q in panel.groupby("method")
    }
    if len(picks) != len(METHODS) or any(
        len(x) != K or len(set(x)) != K for x in picks.values()
    ):
        raise ValueError("Incomplete slots")
    return picks


def receipt():
    files = (
        INPUTS
        + FILES
        + [u / name for u in ROUNDS.values() for name in ["picks.json", "round.json"]]
    )
    return {str(x.relative_to(ROOT)): stamp(x) for x in files}


def frozen():
    if json.loads(CHECK.read_bytes()) != receipt():
        raise ValueError("Changed rankings")
    return [read(n) for n in FILES]


def compute():
    keys, tissue, values = inf.frozen()
    out = r.scores(keys, tissue, values)
    old = r.scores(*r.f.frozen())
    c = out[out.parent.isin(old.parent)]
    if len(c) != 5:
        raise ValueError("Clinical overlap")
    np.testing.assert_allclose(
        c.set_index("parent").to_numpy(),
        old.set_index("parent").loc[c.parent].to_numpy(),
        atol=1e-12,
        rtol=0,
    )
    return out.rename(columns={"parent": "key"})


def run(check):
    links, panel = inf.prep.frozen()
    features = chem.frozen()[1]
    values = compute()
    t = orders(links, panel, features, values)
    for source, dest in ROUNDS.items():
        publish(
            dest / "round.json",
            {
                "title": DATA[source],
                "endpoint": ENDPOINTS[source],
                "source": "research/treatment/current_v17/SYNAPSE_PLAN.md",
                "design": "Retrospective, 52 compounds and five slots. All chemical training families related to the test compounds were removed. No patient outcomes here.",
            },
            check,
        )
        publish(dest / "picks.json", selections(t[t.source == source]), check)
    for filename, tab in zip(FILES, [values, t, method_table()], strict=True):
        publish(filename, tab, check)
    publish(CHECK, receipt(), check)
    frozen()
    print("Locked", len(t), len(METHODS), "methods")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
