"""Known positive controls on fresh generated inputs. One label per independent row."""

import argparse

import numpy as np
import pandas as pd

from iteration_fit import P, it
from three_base import save


def fixture():
    rng = np.random.default_rng(20261225)
    x = rng.uniform(-1, 1, (320, 16))
    g = np.repeat(np.arange(4), 80)
    w = np.r_[np.zeros(12), np.full(4, 0.25)]
    truth = x @ w
    y = np.zeros(len(g), dtype=int)
    shuffled = y.copy()
    for k in range(4):
        ix = np.flatnonzero(g == k)
        y[ix[np.argsort(-truth[ix], kind="stable")[:10]]] = 1
        if k < 3:
            shuffled[ix] = rng.permutation(y[ix])
    return x, g, y, shuffled, w


def run(refit, check):
    x, g, y, shuffled, w = fixture()
    tr = g < 3
    te = g == 3
    rows = []
    logs = []
    for label, target in [("Known", y), ("Shuffle", shuffled)]:
        rules, _, log = it.run(
            x[tr],
            g[tr],
            np.flatnonzero(tr),
            target[tr],
            P / "control" / f"{label}.json.gz",
            refit,
            check,
        )
        logs.append(log.assign(training=label))
        if label == "Known":
            rules.update({"Truth": w, "Reversed": -w})
        for name, u in rules.items():
            s = x[te] @ u
            truth = y[te]
            idx = np.argsort(-s, kind="stable")
            a, b = it.m.pairs(g[te], np.flatnonzero(te), truth)
            rows.append(
                {
                    "training": label,
                    "rule": name,
                    "weight_last_four": u[-4:].sum(),
                    "hits": truth[idx[:5]].sum(),
                    "top10": truth[idx[:10]].sum(),
                    "order": (1 + np.sign(s[a] - s[b])).mean() / 2,
                }
            )
    v = pd.DataFrame(rows)
    if (
        v.loc[v.rule == "Truth", "top10"].item() != 10
        or v.loc[v.rule == "Reversed", "top10"].item() != 0
    ):
        raise ValueError("Broken known-answer test")
    save(P / "control" / "results.csv", v, check)
    save(P / "control" / "training.csv", pd.concat(logs, ignore_index=True), check)
    q = x[te]
    truth = y[te]
    samples = np.random.default_rng(20261226).dirichlet(np.full(16, 0.5), size=10000)
    candidates = np.vstack([np.full((1, 16), 1 / 16), samples])
    scores = q @ candidates.T
    ix = np.argsort(-scores, axis=0, kind="stable")
    hits = truth[ix[:5]].sum(0)
    order = np.zeros(len(hits))
    for j in np.flatnonzero(truth):
        order += (1 + np.sign(scores[j] - scores[truth == 0])).mean(0) / 2 / truth.sum()
    rows = []
    for record in v.to_dict(orient="records") + [
        {"training": "Fixed", "rule": "Equal", "hits": int(hits[0]), "order": order[0]}
    ]:
        rows.append(
            {
                "training": record["training"],
                "rule": record["rule"],
                "hits": record["hits"],
                "order": record["order"],
                "random_hit_ties_or_better": int((hits[1:] >= record["hits"]).sum()),
                "random_order_ties_or_better": int(
                    (order[1:] >= record["order"] - 1e-12).sum()
                ),
                "draws": len(samples),
            }
        )
    save(P / "control" / "random.csv", pd.DataFrame(rows), check)
    save(
        P / "control" / "counts.csv",
        pd.DataFrame({"hits": range(6), "draws": np.bincount(hits[1:], minlength=6)}),
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
