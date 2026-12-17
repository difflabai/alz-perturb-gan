"""Reuse the released sixteen-weight search on a panel independent of old scores."""

import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd

from choose import (
    HERE,
    PREVIOUS,
    PRIMARY,
    ROUND,
    STUDY,
    TRAIN,
    emit,
    frame,
    stamp,
)
from make import GEN, LEVELS, SIX, VARS, VIEWS

if len(VARS) != 16:
    raise ValueError("Incorrect dimension")
import fit
from fixed import LABELS, LINE, SEEDS

BASE = ["Median", "Full ridge", "Direct ridge"]
FINAL = fit.FINAL
K = fit.K


def candidates(a, seed, check=False, replay=False):
    with patch.multiple(fit, HERE=HERE, FEATURES=VARS, emit=emit):
        v, q = fit.candidates(a, seed, check, replay)
    # The old post-hoc swaps refer to different inputs. Rebuild for these columns.
    del v[f"Remove new {seed}"], v[f"Measured {seed}"]
    swap = v[f"ParticleGAN {seed}"].copy()
    for i, j in zip(VIEWS, GEN, strict=True):
        swap[VARS.index(i)] += swap[VARS.index(j)]
        swap[VARS.index(j)] = 0
    v[f"Direct swap {seed}"] = swap
    return v, q


def inputs():
    a = frame(HERE / "features.csv")
    a = a[a.scope.eq("all")].copy().reset_index(drop=True)
    if not a.label.isna().equals(a.fold.eq(-1)) or not a.fold.ge(0).equals(
        a.panel.eq(TRAIN)
    ):
        raise ValueError("Labels")
    if (
        a.groupby("family").fold.nunique().max() != 1
        or a.duplicated(["panel", "key"]).any()
    ):
        raise ValueError("Families")
    if (
        set(a.fold) != set(range(-1, 5))
        or a.groupby("fold").size().min() < 4
        or a.n.min() < 3
        or not np.isfinite(a[VARS]).all().all()
    ):
        raise ValueError("Missing sources")
    return a


def learn(check=False, replay=False):
    a = inputs()
    train = a.fold.ge(0).to_numpy()
    raw = a[VARS].to_numpy()
    y = a.label.to_numpy()
    x, mu, sd = fit.normalize(raw, train)
    emit(
        "transforms.csv",
        pd.DataFrame({"feature": VARS, "mean": mu, "scale": sd}),
        check,
    )
    weights = {}
    logs = []
    for seed in SEEDS:
        w, t = candidates(a, seed, check, replay)
        weights.update(w)
        logs.extend(t)
    emit(
        "weights.csv",
        pd.DataFrame(weights, index=VARS).T.rename_axis("method").reset_index(),
        check,
    )
    emit("search.csv", pd.DataFrame(logs), check)
    scores = {k: x @ v for k, v in weights.items()}
    ridges = []
    for frac in [25, 50, 75, 100]:
        keep = fit.smaller(a, frac)
        if (keep & ~train).any():
            raise ValueError("Listed drug in training")
        for name, cols in [
            ("Full ridge", VARS),
            ("Direct ridge", VIEWS + LEVELS),
            ("Six ridge", SIX),
        ]:
            use = [VARS.index(k) for k in cols]
            b, inter = fit.regression(raw, y, use, keep)
            label = name if frac == 100 else f"{name} {frac}%"
            scores[label] = raw @ b + inter
            ridges.append(
                dict(
                    model=label,
                    fraction=frac,
                    families=a[keep].family.nunique(),
                    drugs=keep.sum(),
                    intercept=inter,
                    **dict(zip(VARS, b, strict=True)),
                )
            )
    emit("ridge.csv", pd.DataFrame(ridges), check)
    for label in [*VIEWS, *GEN]:
        scores[label] = a[label]
    scores["Available lines"] = a.n
    scores["High level"] = a.high
    z = pd.DataFrame(scores)
    if not np.isfinite(z.to_numpy()).all():
        raise ValueError("Nonfinite scores")
    out = pd.concat([a[["panel", "key", "family", "previous"]], z], axis=1)
    test = out[out.panel != TRAIN].copy().reset_index(drop=True)
    old = frame(PREVIOUS / "predictions.csv.gz").set_index("key")
    q = out[(out.panel != PRIMARY) & out.previous]
    np.testing.assert_allclose(
        q["Six ridge"], old.loc[q.key, "New ridge"], atol=1e-12, rtol=0
    )
    emit("predictions.csv.gz", test, check)
    ranked = test.melt(
        id_vars=["panel", "key", "family", "previous"],
        var_name="rule",
        value_name="score",
    )
    ranked = ranked.sort_values(
        ["panel", "rule", "score", "key"], ascending=[True, True, False, True]
    )
    ranked["rank"] = ranked.groupby(["panel", "rule"]).cumcount() + 1
    if ranked.groupby(["panel", "rule"]).size().groupby(level=0).nunique().max() != 1:
        raise ValueError("Coverage")
    choices = ranked[ranked["rank"] <= K]
    emit("lists.csv", choices, check)
    primary = choices[choices.panel == PRIMARY]
    n = int(test.panel.eq(PRIMARY).sum())
    if n >= K:
        picks = {k: t.key.to_list() for k, t in primary.groupby("rule")}
        emit(ROUND / "picks.json", picks, check)
        emit(
            ROUND / "round.json",
            {
                "title": LABELS[STUDY] + " · two levels within the blood estimate",
                "endpoint": f"First plate and remaining plates each clear the direct gene cutoff at two levels in {LINE} at 24 hours. This is a lab signal only.",
                "design": f"Historical replay. Ten choices among {n} medicines. Levels chosen using coverage and a lower blood estimate. Held out all listed chemical families. Growth and treatment outcomes are separate.",
                "source": "research/treatment/paired_levels/PLAN.md",
            },
            check,
        )
    emit(
        "freeze.json",
        {
            k: stamp(HERE / k)
            for k in [
                "coverage.csv",
                "inputs.json",
                "features.csv",
                "predictions.csv.gz",
                "lists.csv",
                "weights.csv",
                "ridge.csv",
                "PLAN.md",
            ]
        },
        check,
    )
    print(STUDY, len(scores), len(test), n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--replay", action="store_true")
    learn(**vars(p.parse_args()))
