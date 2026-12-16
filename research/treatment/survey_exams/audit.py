"""Sensitivity checks, designed after seeing the main results. No replacement of primary comparisons."""

import numpy as np
import pandas as pd

from exams import CLUSTER, attach, check, features, linearize, score_fit, standard
from select_users import (
    HERE,
    SET,
    STUDY,
    cohorts,
    pairs,
    read_args,
    read_module,
    save,
    sources,
)


def sensitivity(people, rx, clusters, exam):
    _selected, users = pairs(people, rx)
    results = pd.read_csv(HERE / "results.csv", keep_default_na=False)
    primary = results[results.decision.eq("comparable")]
    tests = []
    for r in primary.itertuples():
        all_users = attach(users[r.first], exam)
        cases = all_users[all_users.complete].copy()
        y = cases.y.to_numpy()
        a = cases["first"].to_numpy()
        x = standard(features(cases))
        w = cases.weight.to_numpy()

        def contrast(x, a, y, w):
            mt, mr, _ = linearize(x, a, y, score_fit(x, a, w))
            return mt - mr

        # Refit from scratch leaving out each public design cluster in turn.
        dropped = []
        for i in cases.groupby(CLUSTER).indices.values():
            keep = np.ones(len(cases), dtype=bool)
            keep[i] = False
            dropped.append(
                contrast(standard(features(cases[keep])), a[keep], y[keep], w[keep])
            )
        row = {
            "first": r.first,
            "second": r.second,
            "min_drop_cluster": min(dropped),
            "max_drop_cluster": max(dropped),
            "equal_weights": contrast(x, a, y, np.ones_like(w)),
        }
        if STUDY == "osteo":
            other = check(all_users[all_users.cycle.ne("H")], clusters, "all", [])
            row["without_2013"] = other["decision"]
            row["difference_without_2013"] = other.get("difference", "")
        tests.append(row)
    return pd.DataFrame(tests)


def coverage():
    root = HERE.parent
    drugs = pd.read_csv(root / "plasma_review/current.csv", keep_default_na=False)[
        ["key", "name", "result", "gap"]
    ]
    follow = pd.read_csv(root / "missing_levels/comparisons.csv", keep_default_na=False)
    tests = pd.read_csv(root / "cell_checks/lookup.csv", keep_default_na=False)
    trials = pd.read_csv(root / "other_trials/medicines.csv", keep_default_na=False)
    roster = pd.read_csv(HERE / "pairs.csv", keep_default_na=False)
    results = pd.read_csv(HERE / "results.csv", keep_default_na=False)
    drugs["gap"] = drugs.gap.ne("").astype(int)
    drugs["two_levels"] = drugs.key.isin(follow.key).astype(int)
    drugs["cell_test"] = drugs.key.isin(tests.key).astype(int)
    drugs["trial_link"] = drugs.key.isin(
        trials.loc[(trials.prior + trials.additional) > 0, "key"]
    ).astype(int)

    def covered(z):
        return drugs.name.isin(set(z["first"]) | set(z["second"])).astype(int)

    drugs["planned"] = covered(roster)
    drugs["users"] = covered(roster[roster.selected == 1])
    drugs["compared"] = covered(results[results.decision == "comparable"])
    drugs["comparisons"] = drugs.name.map(
        lambda n: "|".join(
            r.second if n == r.first else r.first
            for r in results.itertuples()
            if r.decision == "comparable" and n in (r.first, r.second)
        )
    )
    drugs["new_comparison"] = (
        drugs.compared * drugs.gap * (1 - drugs.trial_link) * (1 - drugs.cell_test)
    )
    # Include every model and the frozen lists even if none of the proposed
    # tests overlap. Do not compare exam results with a model's prediction.
    rows = []
    p = drugs
    totals = [
        "gap",
        "two_levels",
        "cell_test",
        "trial_link",
        "planned",
        "users",
        "compared",
        "new_comparison",
    ]

    def record(name, panel, frame):
        rows.append(
            dict(
                panel=panel,
                list=name,
                medicines=len(frame),
                **{k: int(frame[k].sum()) for k in totals},
            )
        )

    record("all", "screen", p)
    record("unresolved", "screen", p[p.gap == 1])
    record("two levels", "screen", p[p.two_levels == 1])
    record(
        "no trial or cell link",
        "screen",
        p[(p.gap == 1) & (p.cell_test == 0) & (p.trial_link == 0)],
    )
    for path in [
        "2026-12-15-products",
        "2026-12-16-order-ten",
        "2026-12-16-order-lower",
    ]:
        import json

        choices = json.loads((root.parent / "rounds" / path / "picks.json").read_text())
        for name, keys in choices.items():
            frame = p[p.key.isin(keys)]
            if len(frame) != len(keys):
                raise ValueError("Check scope of frozen predictions")
            record(name, path, frame)
    return {"coverage": pd.DataFrame(rows), "medicines": drugs}


if __name__ == "__main__":
    args = read_args()
    sources(args)
    for name, table in coverage().items():
        save(table, name, args.write)
    save(
        sensitivity(*cohorts(args.cache), read_module(args.cache, SET["exam"])),
        "sensitivity",
        args.write,
    )
    print(STUDY, "sensitivity and coverage checked")
