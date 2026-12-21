"""Pool the list of questions for multiplicity only. No cross-disease pooling of trial effects."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_pairs as pairs
    from additional_pairs import HERE, D, P, ev, publish, rank, stamp
require_local(pairs, rank, ev)
ENV = {"copd": "LUNG", "osteo": "BONE", "alz": "NEURON"}
SOURCE = P / "method_family.csv"
OUTPUT = P / "adjusted.csv"
STORE = P / "adjusted.json"


def read_local(p):
    pair_file = p / "pairs.json"
    methods = p / "methods.csv"
    record = json.loads(pair_file.read_text())
    if record["treatment/current_v17/additional/methods.csv"] != stamp(methods):
        raise ValueError("Changed pair results")
    return pd.read_csv(methods, float_precision="round_trip")


def validate(frame):
    if set(frame.project) != set(ENV) or len(frame) != 87:
        raise ValueError("Expected three complete projects")
    for _, t in frame.groupby("project"):
        if set(t.method) != set(rank.METHODS) or len(t) != 29:
            raise ValueError("Unexpected methods")
    if (
        not frame.budget.eq(13).all()
        or not (frame.clear + frame.wrong + frame.unknown).eq(13).all()
    ):
        raise ValueError("Unequal budgets")
    if not (frame.p.isna() == frame.informative.eq(0)).all():
        raise ValueError("Missing test result")
    return frame.assign(holm=ev.holm(frame.p))


def run(import_all, check):
    if import_all:
        tabs = [
            read_local(
                Path(os.environ[v])
                / "research"
                / "treatment"
                / "current_v17"
                / "additional"
            ).assign(project=k)
            for k, v in ENV.items()
        ]
        table = pd.concat(tabs, ignore_index=True)
        validate(table)
        publish(SOURCE, table, check)
    frame = pd.read_csv(SOURCE, float_precision="round_trip")
    pd.testing.assert_frame_equal(
        frame[frame.project == D].drop(columns="project").reset_index(drop=True),
        read_local(P),
        check_exact=True,
        check_dtype=False,
    )
    final = validate(frame)
    publish(OUTPUT, final[final.project == D], check)
    publish(
        STORE,
        {
            str(f.relative_to(HERE)): stamp(f)
            for f in [
                SOURCE,
                OUTPUT,
                pairs.STORE,
                HERE / "additional_family.py",
                HERE / "metabolic_math.py",
            ]
        },
        check,
    )
    print(
        final.loc[
            final.method == rank.MAIN,
            ["project", "clear", "wrong", "informative", "estimate", "p", "holm"],
        ].to_string(index=False)
    )
    print("Hypotheses", len(final), "adjusted below 0.05", sum(final.holm < 0.05))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--import-all", action="store_true")
    run(**vars(cli.parse_args()))
