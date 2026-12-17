"""Open the fixed target measurements after the ranking lock."""

import argparse

import numpy as np
import pandas as pd

from comparison import HERE, PROJECTS, ROOT, STUDY, decisions, read, save
from learn import CONTROL, FINAL, META, K, check_lock, top

REPEAT = "direct_repeat_" + STUDY
HIT = "direct_hit_" + STUDY
GEN = "separate_hit_" + STUDY
MAIN = [FINAL, FINAL + " repeat"]


def exceeds(x, limit):
    return np.where(limit.isna(), "unknown", np.where(x > limit, "above", "within"))


def assess():
    check_lock()
    ranks = read(HERE / "scores.csv.gz")
    cal = read(HERE / "calibration.csv").set_index("axis")
    table = read(HERE / "listed.csv.gz")
    controls = read(HERE / "adjusted.csv.gz")
    data = table[["key", "pert_dose", "plates"]].join(decisions(table, cal))
    main = data[data.pert_dose.eq(10)]
    lower = data[data.pert_dose.lt(10)]
    if (
        len(main) + len(lower) != len(data)
        or not lower.key.is_unique
        or not main.key.is_unique
        or not controls.pert_dose.eq(10).all()
    ):
        raise ValueError("Not one pair per drug and level")
    levels = read(ROOT / "individual_wells/levels.csv.gz")
    levels = levels[levels.key.isin(ranks.key) & levels.plates.ge(2)]
    selected = levels[levels.pert_dose.lt(10)].groupby("key").pert_dose.max().to_dict()
    if selected != dict(zip(lower.key, lower.pert_dose, strict=True)):
        raise ValueError("Different lower levels")
    if set(controls.key) != set(
        levels.key[levels.pert_dose.eq(10) & levels.fewest_controls.ge(4)]
    ):
        raise ValueError("Wrong solvent subset")
    fields = [
        "key",
        "pert_dose",
        "plates",
        "anchor",
        "growth",
        "panel",
        "A549",
        "fewest_controls",
    ]
    details = read(ROOT / "parent_levels/current.csv")[
        ["key", "free_peak_min_uM", "result", "reference"]
    ]
    data = data.merge(
        levels[fields], on=["key", "pert_dose", "plates"], validate="1:1", how="left"
    ).merge(details, on="key", validate="m:1", how="left")
    if (
        not data.growth.isin(["clear", "warning", "unknown"]).all()
        or data.result.isna().any()
    ):
        raise ValueError("Missing cross-checks")
    data["blood"] = exceeds(data.pert_dose, data.free_peak_min_uM)
    data["repeat"] = data[REPEAT]
    data["hit"] = data[HIT]
    data["generated"] = data[GEN]
    data["any_alternative"] = data[
        ["direct_repeat_" + s for s in PROJECTS if s != STUDY]
    ].any(axis=1)
    x = ranks[META].merge(
        data[data.pert_dose.eq(10)], on=["key", "plates"], validate="1:1"
    )
    if len(x) != len(ranks) or not x.key.equals(ranks.key):
        raise ValueError("Changed test set")
    cols = [
        "pert_dose",
        "plates",
        "repeat",
        "hit",
        "generated",
        "direct_margin",
        "growth",
        "anchor",
        "panel",
        "A549",
        "blood",
    ]
    low = data[data.pert_dose.lt(10)].set_index("key")[cols].add_prefix("lower_")
    solvent = (
        controls[["key"]]
        .join(decisions(controls, cal))
        .set_index("key")[[REPEAT, HIT, GEN, "direct_margin"]]
    )
    solvent.columns = [
        "adjusted_repeat",
        "adjusted_hit",
        "adjusted_generated",
        "adjusted_margin",
    ]
    x = x.join(low, on="key", validate="1:1").join(solvent, on="key", validate="1:1")
    # Descriptive bridge to the older, full-gene endpoint. No change to the locked test.
    prior = read(ROOT / "shared_tests/measurements.csv")
    prior = prior[prior.level_uM.eq(10)].set_index("key")
    x = x.join(
        prior[["first", "others", "cut", "repeat"]].add_prefix("previous_"),
        on="key",
        validate="1:1",
    )
    if not x.previous_repeat.isin([0, 1]).all():
        raise ValueError("Missing earlier observation")
    x["previous_repeat"] = x.previous_repeat.astype(bool)
    x["both_rules"] = x.previous_repeat & x.hit
    return ranks, x


def counts(t):
    matched = t[t.hit]
    return {
        "drugs": len(t),
        "families": t.cluster.nunique(),
        "drug_plate_rows": int(t.plates.sum()),
        "first_and_rest": int(t.repeat.sum()),
        "hits": len(matched),
        "earlier_repeats": int(t.previous_repeat.sum()),
        "both_rules": int(t.both_rules.sum()),
        "generated": int(t.generated.sum()),
        "both": int((t.hit & t.generated).sum()),
        "different": int((t.hit != t.generated).sum()),
        "other_repeats": int(t.any_alternative.sum()),
        "warning": int(matched.growth.eq("warning").sum()),
        "unknown_growth": int(matched.growth.eq("unknown").sum()),
        "clear": int(matched.growth.eq("clear").sum()),
        "above": int(matched.blood.eq("above").sum()),
        "unknown_blood": int(matched.blood.eq("unknown").sum()),
        "within": int(matched.blood.eq("within").sum()),
        "lower_tested": int(t.lower_hit.notna().sum()),
        "lower_hits": int(t.lower_hit.eq(True).sum()),
        "lower_matched": int(matched.lower_hit.notna().sum()),
        "both_levels": int(matched.lower_hit.eq(True).sum()),
        "lower_within": int((t.lower_hit.eq(True) & t.lower_blood.eq("within")).sum()),
        "lower_clear_within": int(
            (
                t.lower_hit.eq(True)
                & t.lower_blood.eq("within")
                & t.lower_growth.eq("clear")
            ).sum()
        ),
        "controls": int(t.adjusted_hit.notna().sum()),
        "controls_matched": int(matched.adjusted_hit.notna().sum()),
        "controls_held": int(matched.adjusted_hit.eq(True).sum()),
        "controls_total": int(t.adjusted_hit.eq(True).sum()),
    }


def compare(ranks, x):
    """Paired family weights on fixed lists. No independent-trial claim."""
    methods = ranks.columns[len(META) :]
    ixs = top(ranks[list(methods)].values)
    groups, labels = pd.factorize(x.cluster, sort=True)
    rng = np.random.default_rng(170317)
    weights = rng.exponential(size=(5000, len(labels)))
    draws = {}
    rows = []
    ix = {}
    score = x.direct_margin.to_numpy()
    for method, selection in zip(methods, ixs.T, strict=True):
        ix[method] = selection
        sample = x.iloc[selection]
        w = weights[:, groups[selection]]
        draws[method] = (w @ score[selection]) / w.sum(axis=1)
        rows.append(
            dict(
                method=method,
                **counts(sample),
                missing=int(sample.hit.isna().sum()),
                mean=sample.direct_margin.mean(),
                spearman=ranks[method].rank().corr(x.direct_margin.rank()),
            )
        )
    summary = pd.DataFrame(rows)
    pairs = []
    for model in MAIN:
        for comparator in methods:
            if comparator == model:
                continue
            a, b = x.iloc[ix[model]], x.iloc[ix[comparator]]
            diff = draws[model] - draws[comparator]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            gain = int(a.hit.sum() - b.hit.sum())
            include = not comparator.startswith(FINAL)
            pairs.append(
                {
                    "method": model,
                    "comparator": comparator,
                    "shared": len(set(a.key) & set(b.key)),
                    "gain": gain,
                    "delta": a.direct_margin.mean() - b.direct_margin.mean(),
                    "low": lo,
                    "high": hi,
                    "required": include,
                    "clears": gain >= 2 and lo > 0,
                }
            )
    paired = pd.DataFrame(pairs)
    if len(paired) != 2 * (len(methods) - 1) or not summary.drugs.eq(K).all():
        raise ValueError("Missing comparison")
    return summary, paired


def evaluate(check):
    ranks, x = assess()
    summary, paired = compare(ranks, x)
    total = []
    by_pattern = []
    for scope, t in [("all", x), ("all three", x[x.all_three])]:
        total.append(dict(scope=scope, **counts(t)))
        for view in ["direct", "separate"]:
            for target in PROJECTS:
                by_pattern.append(
                    {
                        "scope": scope,
                        "view": view,
                        "pattern": target,
                        "n": len(t),
                        "repeated": t[view + "_repeat_" + target].sum(),
                        "closest": t[view + "_win_" + target].sum(),
                        "hits": t[view + "_hit_" + target].sum(),
                    }
                )
    front = [
        "name",
        "key",
        "hit",
        "repeat",
        "generated",
        "growth",
        "blood",
        "lower_pert_dose",
        "lower_hit",
        "lower_growth",
        "lower_blood",
        "adjusted_hit",
        "result",
    ]
    table = x[front + [c for c in x.columns if c not in front]].sort_values("name")
    save("drugs.csv", table, check)
    save("matches.csv", table[table.hit], check)
    save("outcomes.csv", pd.DataFrame(total), check)
    save("patterns_compared.csv", pd.DataFrame(by_pattern), check)
    save("methods.csv", summary, check)
    save("comparisons.csv", paired, check)
    print(
        STUDY,
        "hits",
        x.hit.sum(),
        "both levels",
        x.loc[x.hit, "lower_hit"].eq(True).sum(),
        "two-run target",
        bool(paired.loc[paired.required, "clears"].all()),
    )
    for suffix in ("", " repeat"):
        pair = paired.loc[
            (paired.method == FINAL + suffix) & (paired.comparator == CONTROL + suffix)
        ]
        if len(pair) != 1:
            raise ValueError("Missing measured substitute")
        print(
            "Fixed-weight swap",
            int(pair.shared.iloc[0]),
            "shared, hit difference",
            int(pair.gain.iloc[0]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    evaluate(parser.parse_args().check)
