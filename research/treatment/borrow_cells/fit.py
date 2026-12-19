"""Run each matched ParticleGAN optimization separately. Never read test outcomes."""

import argparse
import sys

import numpy as np
import pandas as pd

from study import (
    HERE,
    MAIN,
    MODES,
    OLD,
    SEEDS,
    STUDY,
    models,
    read,
    roster,
    save,
)

sys.path.insert(0, str(OLD))
from search import KEEP, fitness, search, spec


def obtain(percent=100):
    a = read(HERE / f"features_{percent}.csv.gz")
    if (
        not a.outcome.isna().equals(a.fold.eq(-1))
        or a.fold.value_counts().min() < 10
        and percent == 100
    ):
        raise ValueError("Labels or fold sizes")
    return a, np.tanh(10 * (a[models].to_numpy() - a.center.to_numpy()[:, None]))


def run(mode, seed, check):
    cfg = spec()
    if cfg["recipe"] != "unified_v17" or cfg["release"] != "0.19.0":
        raise ValueError("Version")
    t, x = obtain()
    if not t.key.equals(roster().key):
        raise ValueError("Model input order")
    if mode == "without":
        x[:, 13:] = 0.0
    record = []
    for attempt in ["original", "reverse", "draw"]:
        try:
            chosen, log, proposals = search(
                None, t.rename(columns={"outcome": "development"}), t, x, seed, attempt
            )
        except RuntimeError as exc:
            if not str(exc).startswith("Numerical failure at step "):
                raise
            record.append({"order": attempt, "result": str(exc)})
            print(STUDY, mode, seed, attempt, str(exc), flush=True)
            continue
        record.append({"order": attempt, "result": "finished"})
        break
    else:
        raise ValueError("All attempts failed")
    chosen = {k.removesuffix(" repeat"): v for k, v in chosen.items()}
    e = proposals["examples"]
    raw = proposals[MAIN]
    proposals["Unchanged"] = e
    proposals["Centered"] = np.clip(e + raw - raw.mean(0), -1, 1)
    extra = []
    for name in ["Unchanged", "Centered"]:
        w = proposals[name]
        for fold, keep in [(3, 4), (4, 1)]:
            use = t.fold.eq(fold)
            order, hits, means, idx = fitness(
                w, x[use], t[use].outcome.to_numpy(), t[use].cutoff.to_numpy()
            )
            extra.append(
                {
                    "method": name,
                    "seed": seed,
                    "stage": fold + 1,
                    "n": len(w),
                    "sd": w.std(0).mean(),
                    "unique_rules": len(np.unique(w, axis=0)),
                    "distinct_sets": len({tuple(sorted(i)) for i in idx.T}),
                    "best_hits": hits[order[0]],
                    "best_mean": means[order[0]],
                }
            )
            w = w[order[:keep]]
        chosen[name] = w[0]
    prefix = f"{mode}_{seed}"
    log = pd.concat([log, pd.DataFrame(extra)], ignore_index=True)
    w = pd.DataFrame(chosen, index=models).T.rename_axis("method").reset_index()
    draws = []
    for name, v in proposals.items():
        if v.shape != (KEEP, 16):
            raise ValueError("Draw count")
        f = pd.DataFrame(v, columns=models)
        f.insert(0, "index", np.arange(KEEP))
        f.insert(0, "method", name)
        draws.append(f)
    save(
        {
            "release": cfg["release"],
            "recipe": cfg["recipe"],
            "wheel": cfg["wheel_sha256"],
            "seed": seed,
            "mode": mode,
            "attempts": record,
        },
        prefix + ".json",
        check,
    )
    save(log, prefix + "_search.csv", check)
    save(w, prefix + "_weights.csv", check)
    save(pd.concat(draws, ignore_index=True), prefix + "_draws.csv.gz", check)
    print(STUDY, mode, seed, record, len(chosen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("seed", choices=SEEDS, type=int)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
