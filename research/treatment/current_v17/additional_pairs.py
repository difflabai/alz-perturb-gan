"""Head-to-head checks. A tie abstains, and a trial is counted once for each rule."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_eval as ev
    from additional_eval import (
        FAIL,
        HERE,
        MAIN,
        PASS,
        UNKNOWN,
        D,
        P,
        Trial,
        conditional,
        data,
        prep,
        publish,
        rank,
        stamp,
    )
require_local(ev, data, prep, rank)
FILES = [
    "active.csv",
    "direction.csv",
    "remove.csv",
    "methods.csv",
    "choices_checked.csv",
]
STORE = P / "pairs.json"


def reverse(x):
    return Trial(x.control, x.m, x.active, x.n)


def orient(t):
    r = ev.row(t)
    if (
        {t.left, t.right} != {t.drug, t.against}
        or t.left != t.drug
        or t.left == t.right
    ):
        raise ValueError("Wrong direction")
    if t.preferred not in [t.left, t.right, "tie"]:
        raise ValueError("Unknown arm")
    if r is None or t.preferred == "tie":
        return None
    return r if t.preferred == t.drug else reverse(r)


def grade(r):
    z = conditional([r] if r else [])
    return PASS if z["high"] < 1 else FAIL if z["low"] > 1 else UNKNOWN


def decisions(c, f):
    x = f[(f.term == MAIN) & f.series.isin(["peptide", "pair"])][
        ["trial", "series", "drug", "against", "status", "a", "n", "b", "m"]
    ]
    t = c.merge(x, on=["trial", "series"], how="left", validate="many_to_one")
    if len(x) != 15 or not t.status.isin(["complete", "absent", "incomplete"]).all():
        raise ValueError("Missing assignment")
    out = []
    for r in x.itertuples():
        b = ev.row(r)
        v = conditional([b] if b else [])
        winner = r.drug if v["high"] < 1 else r.against if v["low"] > 1 else "unknown"
        j = dict(trial=r.trial, winner=winner, **v)
        out.append(j)
    a = x.merge(pd.DataFrame(out), on="trial", validate="one_to_one")
    gold = a.set_index("trial").winner
    t["outcome"] = [
        UNKNOWN
        if u.preferred == "tie" or gold[u.trial] == "unknown"
        else PASS
        if gold[u.trial] == u.preferred
        else FAIL
        for u in t.itertuples()
    ]
    choices = t[t.series == "pair"].copy()
    choices["pair_name"] = [
        "/".join(sorted((a, b)))
        for a, b in zip(choices.left, choices.right, strict=True)
    ]
    choices["direction"] = [
        x.direction if (x := orient(r)) and x.useful else np.nan
        for r in choices.itertuples()
    ]
    keys = (
        choices[["key", "outcome"]]
        .drop_duplicates()
        .rename(columns={"key": "id"})
        .sort_values("id")
    )
    if not keys.id.is_unique:
        raise ValueError("Inconsistent pair answers")
    return a, choices, keys, t[t.series == "peptide"]


def assess(choices):
    out = []
    removed = []
    main = choices[choices.method == rank.MAIN].set_index(
        "trial", verify_integrity=True
    )
    for method, g in choices.groupby("method"):
        t = g.set_index("trial", drop=False, verify_integrity=True).loc[main.index]
        if len(t) != 13:
            raise ValueError("Unequal budgets")
        common = main.key.eq(t.key)
        margin = int((main.outcome == PASS).sum() - (t.outcome == PASS).sum())
        gain = margin - int(
            (~common & t.outcome.eq(UNKNOWN) & t.preferred.ne("tie")).sum()
        )
        up = margin + int(
            (~common & main.outcome.eq(UNKNOWN) & main.preferred.ne("tie")).sum()
        )
        choices_by_trial = {r.trial: orient(r) for r in t.itertuples()}

        def summarize(mask, choices_by_trial=choices_by_trial):
            return conditional(
                [
                    x
                    for k, x in choices_by_trial.items()
                    if x is not None and k not in mask
                ]
            )

        z = summarize(set())
        out.append(
            dict(
                method=method,
                label=t.label.iloc[0],
                budget=len(t),
                abstain=int(t.preferred.eq("tie").sum()),
                clear=int(t.outcome.eq(PASS).sum()),
                wrong=int(t.outcome.eq(FAIL).sum()),
                unknown=int(t.outcome.eq(UNKNOWN).sum()),
                common=int(common.sum()),
                gain=margin,
                gain_min=gain,
                gain_max=up,
                **z,
            )
        )
        repeated = t.pair_name.duplicated(keep=False)
        for label, mask in [
            ("all repeated pairs", repeated),
            *[(trial, t.trial.eq(trial)) for trial in t.trial],
            *[(a, t.pair_name.eq(a)) for a in sorted(t.pair_name[repeated].unique())],
        ]:
            removed.append(
                dict(method=method, removed=label, **summarize(set(t.trial[mask])))
            )
    scores = pd.DataFrame(out)
    scores["advance"] = (
        scores.method.eq(rank.MAIN)
        & (
            (scores.method == rank.MAIN) | ((scores.gain >= 2) & (scores.gain_min > 0))
        ).all()
    )
    return scores, pd.DataFrame(removed)


def run(check):
    f = data.frozen()
    c = rank.frozen()[1]
    a, t, keys, peptide = decisions(c, f)
    order, drops = assess(t)
    # All three studies use the same rules but different profiles and labels.
    # Apply Holm after all three projects have contributed their results.
    publish(rank.ROUND / "outcomes.csv", keys, check)
    for file, table in zip(FILES, [a, t, drops, order, peptide], strict=True):
        publish(P / file, table, check)
    paths = [
        data.LOCK,
        rank.LOCK,
        HERE / "additional_pairs.py",
        HERE / "additional_eval.py",
        HERE / "metabolic_math.py",
        rank.ROUND / "outcomes.csv",
        *[P / n for n in FILES],
    ]
    publish(
        STORE, {str(f.relative_to(HERE.parents[1])): stamp(f) for f in paths}, check
    )
    print(
        D,
        order[
            order.method.isin([rank.MAIN, "balanced_direct", "alphabetical"])
        ].to_string(index=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
