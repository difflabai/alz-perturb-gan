"""Replay earlier, already public growth warnings with the precision diagnostic."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

# isort: off
from comparison import output, sha
from precision import PRIOR, diagnostic, prior, propose
# isort: on

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK.parent / "growth_transfer"))
from assess_transfer import observations, top, unmask, weights
from decide import COMP, design
from locked import verify_freeze
from results_io import KEY, read


def evaluate(seed):
    x, y, w, t = design(100)
    rng = np.random.default_rng(seed)
    start = rng.uniform(-1, 1, (64, 16))

    def loss(mix):
        return np.average(
            (x @ softmax(4 * mix, axis=1).T - y[:, None]) ** 2, axis=0, weights=w
        )

    examples = start[np.argsort(loss(start), kind="stable")[:24]]
    log = []
    batches = []
    with diagnostic(log):
        for step, vs in propose(examples, seed):
            v = vs[np.argmin(loss(vs))]
            batches.append(
                pd.DataFrame(vs, columns=COMP).assign(
                    step=step, seed=seed, error=loss(vs)
                )
            )
    if step != 1200 or (seed == 22 and log[0]["step"] != 14) or (seed == 251 and log):
        raise ValueError("Unexpected replay")
    raw = read(Path("predictions_100.csv.gz"))
    estimate = t[KEY].copy()
    estimate["replay"] = np.clip(t[COMP].to_numpy() @ softmax(4 * v), 0, 1)
    raw = raw.merge(estimate, on=KEY, how="left", validate="1:1")
    if not raw.replay.notna().all() or len(raw) != len(estimate):
        raise ValueError("Misaligned predictions")
    if seed == 251:
        np.testing.assert_allclose(
            raw["replay"], raw["ParticleGAN repeat"], atol=1e-12, rtol=0
        )
    scored = unmask(raw, observations(), read(Path("blood.csv")))
    rows = []
    for name, q in scored.groupby("test"):
        for scope, g in [("all", q), ("within", q[q.within])]:
            a = top(g, "replay")
            r = g[g.warning.notna()]
            rows.append(
                {
                    "seed": seed,
                    "test": name,
                    "scope": scope,
                    "events": len(log),
                    "brier": np.average(
                        (r.warning - r.replay) ** 2, weights=weights(r)
                    ),
                    "hits": int(a.warning.sum()),
                    "unknown": int(a.warning.isna().sum()),
                    "ids": " ".join(a.id),
                }
            )
    return rows, batches, log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha(prior.__file__) != PRIOR or os.environ.get("MKL_CBWR") != "COMPATIBLE":
        raise ValueError("Use registered build")
    os.chdir(WORK.parent / "growth_transfer")
    verify_freeze()
    rows = []
    batches = []
    changes = {}
    for s in [22, 251]:
        r, b, detail = evaluate(s)
        rows += r
        batches += b
        changes[str(s)] = detail
    os.chdir(WORK)
    output("legacy.csv", pd.DataFrame(rows), args.check)
    output("legacy_proposals.csv.gz", pd.concat(batches), args.check)
    path = WORK / "legacy.json"
    data = json.dumps(changes, indent=2) + "\n"
    if args.check:
        if data != path.read_text():
            raise ValueError("Changed log")
    else:
        path.write_text(data)
    print(pd.DataFrame(rows).drop(columns="ids").to_string(index=False))
