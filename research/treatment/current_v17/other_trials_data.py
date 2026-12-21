"""Reconstruct the additional comparisons and freeze training exclusions."""

import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_data as prior
    import linked_fit as a
    from linked_fit import HERE, publish, stamp
require_local(prior, a)

OUT = HERE / "other_trials"
PLAN = HERE / "OTHER_TRIALS_PLAN.md"

ROOT = HERE / "comparators"
FILES = [
    ROOT / "reports.csv",
    ROOT / "results.csv",
    HERE / "comparators_choices.csv",
    HERE / "other_trials_review.csv",
    HERE / "comparators_review.csv",
]


def matched(cache, u, r, choice, ref):
    # Extend the accepted unit spelling locally for the SPARK record only.
    if u.trial == "NCT01120691":
        name = "l (liters)"
        scales = FunctionType(
            prior.scales.__code__,
            dict(prior.scales.__globals__, LITRES=prior.LITRES | {name}),
        )
        extract = FunctionType(
            prior.extract.__code__, dict(prior.extract.__globals__, scales=scales)
        )
    else:
        extract = prior.extract
    item = extract(cache, u, SimpleNamespace(**r._asdict(), visit=u.visit), choice, ref)
    if u.unit != ("points" if prior.LUNG else "ADL") or not u.active or not u.control:
        raise ValueError("Wrong comparison")
    left = u.parent or u.drug
    if not left:
        raise ValueError("No test identity")
    key = left if u.against in ("", left) else left + "/" + u.against
    return {**item, "key": key, "design": u.design, "right": u.right, "note": r.comment}


def extract(cache):
    refs, results, choices, review, all_review = [
        pd.read_csv(p, dtype=str, keep_default_na=False) for p in FILES
    ]
    records = all_review[all_review.design != "exclude"]
    if any(
        not v.trial.is_unique or set(v.trial) != set(review.trial)
        for v in [refs, results, choices, review, records]
    ):
        raise ValueError("Incomplete review")
    if not review.comment.str.len().gt(0).all() or not set(review.status) == {
        "retain",
        "skip",
    }:
        raise ValueError("Document every comparison")

    def lookup(df):
        return {r.trial: r for r in df.itertuples(index=False)}

    info, signatures, choices, original = map(lookup, [results, refs, choices, records])
    rows = []
    for r in review.itertuples(index=False):
        u = info[r.trial]
        protocol = original[r.trial]
        if (u.parent, u.against, u.drug, u.right, u.design, u.visit) != (
            protocol.parent,
            protocol.against,
            protocol.left,
            protocol.right,
            protocol.design,
            protocol.visit,
        ):
            raise ValueError("Treatment changed")
        if r.status == "skip":
            if r.record or r.effect:
                raise ValueError("Extra result")
            continue
        rows.append(matched(cache, u, r, choices[r.trial], signatures[r.trial]))
    keys = set(records.parent) | set(records.against)
    names = set(records.left) | set(records.right)
    if prior.LUNG:
        names.update(
            {
                "glycopyrronium",
                "formoterol",
                "tiotropium",
                "olodaterol",
                "aclidinium",
                "fluticasone furoate",
                "vilanterol",
                "beclometasone",
                "budesonide",
            }
        )
    return pd.DataFrame(rows), review, keys - {""}, names - {""}


def build(cache, check):
    data, review, exclude, names = extract(cache)
    train = a.panel()
    if set(review.trial) & set(train.trial) or not data.trial.is_unique:
        raise ValueError("Duplicate trial")
    omit = train.key.isin(exclude) | train.drug.isin(names)
    if not omit.any() or train.loc[~omit, "key"].nunique() < 3:
        raise ValueError("Coverage changed")
    marked = train[["trial", "key", "drug"]].assign(included=~omit)
    for k, f in [
        ("review", review),
        ("pairs", data),
        ("training", marked),
        ("query", data[["trial", "key", "drug", "x"]]),
    ]:
        publish(OUT / (k + ".csv"), f, check)
    sources = [
        *FILES,
        a.OUT / "pairs.csv",
        HERE / "linked_data.py",
        HERE / "other_trials_data.py",
        PLAN,
    ]
    publish(
        OUT / "selection.json",
        {
            "sources": {str(p.relative_to(HERE.parent)): stamp(p) for p in sources},
            "names": sorted(names),
            "keys": sorted(exclude),
            "training_drugs": int(train.loc[~omit, "key"].nunique()),
            "excluded_drugs": sorted(set(train.loc[omit, "drug"])),
            "comparisons": len(review),
            "retained": len(data),
        },
        check,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.cache, args.check)
