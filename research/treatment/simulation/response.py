"""Check predicted RNA against the withheld chemical families and record rank changes."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import screen as s
from simulate import PHASE1, PHASE2, order, verify

REPS = 5000
ROOT = s.HERE / "comparison"


def bootstrap(families):
    """Resample whole connected chemical groups, retaining all drugs each time."""
    names, index = np.unique(families, return_inverse=True)
    n = len(names)
    rng = np.random.default_rng(s.SEED)
    weights = rng.multinomial(n, np.ones(n) / n, size=REPS)
    return weights[:, index]


def interval(values):
    good = np.asarray(values)
    good = good[np.isfinite(good)]
    if not len(good):
        return None, None
    return tuple(np.quantile(good, [0.025, 0.975]))


def controls(predicted, observed, family):
    """Pair each predicted response with its own drug and the wrong drugs."""
    y = s.unit(observed)
    scores = {k: (s.unit(v) * y).sum(axis=1) for k, v in predicted.items()}
    match = s.unit(predicted["ridge"]) @ y.T
    other = family[:, None] != family[None, :]
    if np.any(other.sum(axis=1) == 0):
        raise ValueError("No unrelated comparison")
    scores["wrong_family"] = (match * other).sum(1) / other.sum(1)
    for name in ("constant", "nearest", "wrong_family"):
        scores["vs_" + name] = scores["ridge"] - scores[name]
    v = pd.DataFrame(scores)
    w = bootstrap(family)
    stats = (w @ v.to_numpy()) / w.sum(axis=1, keepdims=True)
    summary = []
    for name, raw, draws in zip(v.columns, v.to_numpy().T, stats.T, strict=True):
        lo, hi = interval(draws)
        summary.append(
            {
                "measure": name,
                "mean": raw.mean(),
                "lower": lo,
                "upper": hi,
                "above_zero": sum(raw > 0),
                "n": len(raw),
            }
        )
    return v, pd.DataFrame(summary)


def profiles(train, panel):
    lock1, lock2 = verify(PHASE1), verify(PHASE2)
    pred = s.forecasts(train, panel)
    obs = s.vectors(panel.index)
    if {m: s.signature(x) for m, x in pred.items()} != lock1["profiles"] or s.signature(
        obs
    ) != lock2["profiles"]["observed"]:
        raise ValueError("Wrong response")
    return pred, obs


def stability(panel, folder):
    t = s.read(folder / "runs.csv.gz")
    z = (
        t[t.method.eq("particles")]
        .pivot(index="key", columns=["fold", "seed"], values="gain")
        .loc[panel.index]
    )
    data = pd.DataFrame(index=panel.index)
    data["positive_fits"] = (z > 0).sum(axis=1)
    data["total_fits"] = z.shape[1]
    data["positive_folds"] = (z.T.groupby(level=0).mean().T > 0).sum(axis=1)
    for seed in s.SEEDS:
        values = z.xs(seed, level=1, axis=1).mean(axis=1)
        data[f"seed_{seed}"] = values
        data[f"rank_{seed}"] = order(values)
    return data


def compare(check):
    train, panel, _ = s.rows()
    predicted, observed = profiles(train, panel)
    raw, summary = controls(
        {m: x.to_numpy() for m, x in predicted.items()},
        observed.to_numpy(),
        panel.family.to_numpy(),
    )
    raw.index = panel.index
    results = panel[["medicine", "family"]].join(raw)
    first, second = [], []
    sensitivity = []
    for path, target in [(PHASE1, first), (PHASE2, second)]:
        t = (
            s.read(path / "ranks.csv")
            .set_index("key", verify_integrity=True)
            .loc[panel.index]
        )
        target.append(t)
        results = results.join(
            t[["particles", "particles_rank", "mean", "mean_rank", "small", "large"]]
            .join(stability(panel, path))
            .add_prefix(path.name + "_")
        )
        for name in (
            "particles",
            "small",
            "large",
            "reverse",
            "mean",
            "observations",
            "projection",
            "centers",
        ):
            for group, k in s.RUNS.items():
                use = t if group == "screen" else t[t.peak_screen]
                top = use.nsmallest(k, "particles_rank")
                sensitivity.append(
                    {
                        "phase": path.name,
                        "pool": group,
                        "method": name,
                        "budget": k,
                        "eligible": len(use),
                        "closer": int((use[name] > 0).sum()),
                        "closer_among_primary": int((top[name] > 0).sum()),
                        "overlap_with_primary": len(
                            set(use.nsmallest(k, name + "_rank").index) & set(top.index)
                        ),
                    }
                )
    p, m = first[0], second[0]
    pg = p.particles.gt(0)
    obs = m.particles.gt(0)
    below = summary[summary.measure.str.startswith("vs_")]
    if len(below) != 3:
        raise ValueError("Missing controls")
    top = p.particles_rank.le(5)
    stats = {
        "eligible": len(results),
        "families": int(panel.family.nunique()),
        "predicted_closer": int(pg.sum()),
        "observed_input_closer": int(obs.sum()),
        "both_closer": int((pg & obs).sum()),
        "either_closer": int((pg | obs).sum()),
        "expected_overlap_random": float(pg.sum() * obs.sum() / len(panel)),
        "rank_correlation": float(
            spearmanr(p.particles_rank, m.particles_rank).statistic
        ),
        "same_top_five": int((top & m.particles_rank.le(5)).sum()),
        "top_five_closer_with_observed_input": int((top & obs).sum()),
        "positive_at_all_steps_in_both": int(
            (
                (p[["particles", "small", "large"]] > 0).all(axis=1)
                & (m[["particles", "small", "large"]] > 0).all(axis=1)
            ).sum()
        ),
        "predictor_cleared_controls": bool(below.lower.gt(0).all()),
    }
    s.save(ROOT / "response.csv", summary.round(9), check)
    s.save(
        ROOT / "drugs.csv",
        results.sort_values("predicted_particles_rank").reset_index().round(9),
        check,
    )
    s.save(ROOT / "sensitivity.csv", pd.DataFrame(sensitivity), check)
    s.save(ROOT / "agreement.json", stats, check)
    print(summary.to_string(index=False))
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    compare(ap.parse_args().check)
