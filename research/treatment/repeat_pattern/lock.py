"""Freeze per-visible-plate forecasts and top ten retests without scoring a second plate."""

import argparse
import json

import numpy as np
import pandas as pd

from data import (
    BANKS,
    BASE,
    HERE,
    ID,
    KEY,
    RIDGE,
    SEEDS,
    STUDY,
    file_sha,
    fit_line,
    mass,
    r,
    read,
    roster,
    scale,
    target,
    write,
)
from generate import choose, inputs, score_function

OLD = {
    "First and level": "Earlier simple",
    "Combined ridge": "Earlier combined",
    "ParticleGAN 1200 / 22": "Earlier ParticleGAN 22",
    "ParticleGAN 1200 / 251": "Earlier ParticleGAN 251",
}
HIGH = "10 µM"
BLOOD = "Within blood estimate"
LOW = "Below 10 µM"
OLDOUT = list(OLD.values())
FAVORITES = [
    "First",
    "First and level",
    "Measured only",
    BASE,
    "Profile",
    "Profile measured",
    "Shuffled pattern",
    "Equal",
    RIDGE,
    "ParticleGAN 1200 / 22",
    "ParticleGAN 1200 / 251",
    "ParticleGAN measured / 22",
    "ParticleGAN measured / 251",
]


def panels(t):
    return [
        (HIGH, t[t.pert_dose.eq(10)]),
        (BLOOD, t[t.within]),
        (LOW, t[t.pert_dose.lt(10)]),
    ]


def first(t):
    # This rule uses only plate identities, level and availability.
    if t.single.any():
        raise ValueError("single")
    return (
        t.sort_values(
            ["key", "pert_dose", "rank", "rna_plate"],
            ascending=[True, False, True, True],
        )
        .drop_duplicates("key")
        .copy()
    )


def choices(z, methods):
    out = []
    for mode, sel in [("ten", z), ("first positives", z[z.direct.gt(r.cutoff())])]:
        for label in methods:
            take = sel.sort_values([label, "key"], ascending=[False, True]).head(10)
            out.append(
                {
                    "budget": mode,
                    "method": label,
                    "eligible": len(sel),
                    "n": len(take),
                    "keys": "|".join(take.key),
                    "plates": "|".join(take.rna_plate),
                }
            )
    return pd.DataFrame(out)


def prior(te):
    f = read("../repeat_value/forecasts.csv.gz", usecols=[*ID, *OLD])
    known = te[~te.single & te.common]
    got = known[ID].merge(f, on=ID, validate="1:1", how="left")
    if got.isna().any().any():
        raise ValueError("missing previous")
    return got.rename(columns=OLD)


def selected_weights(tr, side, seed):
    path = f"search_{side}_{seed}"
    evidence = json.loads((HERE / (path + ".json")).read_text())
    if (
        evidence["held_side"] != side
        or evidence["seed"] != seed
        or evidence["study"] != STUDY
        or evidence["attempts"][-1]["failure"]
    ):
        raise ValueError("Unfinished generator")
    all_runs = read(path + ".csv.gz")
    score = score_function(tr)
    chosen = {}
    for label, z in all_runs.groupby("method", sort=False):
        w = z[BANKS].to_numpy()
        rep = choose(w, label, score)
        if not np.array_equal(rep.selected, z.selected) or not np.array_equal(
            rep.shortlisted, z.shortlisted
        ):
            raise ValueError("Selection changed")
        np.testing.assert_allclose(
            rep[["train", "fold3", "fold4"]], z[["train", "fold3", "fold4"]], atol=1e-13
        )
        chosen[label] = w[rep.selected.to_numpy()].ravel()
    assert len(chosen) == 7
    return chosen


def combine(tr, te, side):
    pred = inputs(te, "visible")
    swap = inputs(te, "swapped")
    train = inputs(tr, "calibrate")
    w = mass(tr)
    y = target(tr)
    mean, std = scale(train, w)

    def standard(v):
        return np.tanh((v - mean) / std)

    a = standard(train)
    b = standard(pred)
    c = standard(swap)
    scores = dict(zip(BANKS, pred.T, strict=True))
    result = []

    def add(label, p, which):
        const, slope = fit_line(a, y, w, p[None, :])
        scores[label] = const + (which @ p) * slope
        result.append(
            {
                "side": side,
                "model": label,
                "offset": const[0],
                "slope": slope[0],
                **dict(zip(BANKS, p, strict=True)),
            }
        )

    add("Equal", np.ones(16) / 16, b)
    u = np.average(a, axis=0, weights=w)
    v = np.average(y, weights=w)
    x = a - u
    q = np.linalg.solve((x.T * w) @ x + np.eye(len(u)), (x.T * w) @ (y - v))
    result.append(
        {
            "side": side,
            "model": RIDGE,
            "offset": v - u @ q,
            "slope": 1,
            **dict(zip(BANKS, q, strict=True)),
        }
    )
    scores[RIDGE] = v + (b - u) @ q
    scores[RIDGE + " measured"] = v + (c - u) @ q
    for seed in SEEDS:
        chosen = selected_weights(tr, side, seed)
        for label, p in chosen.items():
            add(label + " / " + str(seed), p, b)
        add("ParticleGAN measured / " + str(seed), chosen["ParticleGAN 1200"], c)
    out = te[KEY].reset_index(drop=True).join(pd.DataFrame(scores).round(12))
    return out, pd.DataFrame(result)


def inventory():
    files = [
        "PLAN.md",
        "data.py",
        "patterns.py",
        "generate.py",
        "lock.py",
        "settings.csv",
        "profile_scores.csv.gz",
        "propose.csv.gz",
        "calibrate.csv.gz",
        "visible.csv.gz",
        "swapped.csv.gz",
        "forecasts.csv.gz",
        "choices.csv",
        "models.csv",
        "coefficients.csv",
    ]
    for glob in ["search_*.json", "search_*.csv.gz"]:
        files += sorted(x.name for x in HERE.glob(glob))
    files += [
        f"../{p}"
        for p in [
            "growth_transfer/families.csv",
            "target_check/train.csv",
            "target_check/inputs.csv",
            "repurpose/rankings.csv",
            "repurpose/contrasts.csv.gz",
            "formulation.source.json",
            "repurpose/search.py",
            "repurpose/release.py",
            "individual_wells/cutoffs.csv",
            "quality/wells.csv.gz",
            "repeat_value/forecasts.csv.gz",
            "repeat_value/roster.py",
            "repeat_value/learn.py",
            "wider_plates/wells.csv.gz",
            "wider_plates/levels.csv.gz",
            "wider_plates/plates.csv.gz",
            "equal_repeats/plates.csv.gz",
            "equal_repeats/levels.csv.gz",
        ]
    ]
    return {p: file_sha(HERE / p) for p in files}


def run(check):
    tr, te = roster()
    scores, coef = zip(
        *[combine(tr[tr.side != side], te[te.side == side], side) for side in (0, 1)],
        strict=True,
    )
    pred = pd.concat(scores, ignore_index=True).merge(
        read("profile_scores.csv.gz"), on=KEY, validate="1:1"
    )
    for x in ["Reference"]:
        # profile_scores includes the same reference separately.
        np.testing.assert_array_equal(pred[x + "_x"], pred[x + "_y"])
        pred = pred.drop(columns=x + "_y").rename(columns={x + "_x": x})
    methods = [s for s in pred if s not in [*KEY, "replacement"]]
    if (
        not set(FAVORITES) <= set(methods)
        or not np.isfinite(pred[methods]).all().all()
        or len(pred) != len(te)
    ):
        raise ValueError("incomplete")
    predictions = pred.merge(prior(te), on=ID, validate="1:1", how="left")
    assert (
        predictions[OLDOUT].notna().all(axis=1).sum() == (te.common & ~te.single).sum()
    )
    write(
        "models.csv",
        pd.DataFrame(
            {
                "method": methods + OLDOUT,
                "earlier": [False] * len(methods) + [True] * len(OLDOUT),
            }
        ),
        check,
    )
    write("forecasts.csv.gz", predictions.sort_values(KEY, ignore_index=True), check)
    write("coefficients.csv", pd.concat(coef, ignore_index=True), check)
    test = te.merge(predictions, on=KEY, validate="1:1")
    all_picks = []
    for panel, z in panels(test[test.common & ~test.single]):
        block = choices(first(z), methods + OLDOUT)
        all_picks.append(block.assign(panel=panel))
    write("choices.csv", pd.concat(all_picks, ignore_index=True), check)
    write(
        "lock.json",
        {
            "study": STUDY,
            "hashes": inventory(),
            "n": len(te),
            "methods": len(methods),
            "cutoff": r.cutoff(),
        },
        check,
    )
    print(
        STUDY,
        len(te),
        len(methods),
        "forecast methods",
        len(OLDOUT),
        "prior comparisons",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
