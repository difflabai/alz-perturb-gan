"""Compare the two frozen add-on choices to TEAM-AD and show sensitivity to representation."""

import argparse
import json

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import vitamin_rank as rank
    import vitamin_trial as trial
    from vitamin_rank import HERE, IDS, LOCK, MAIN, ROUND, E, M, P, publish, stamp
require_local(trial, rank, rank.inf)
DIRECTIONS = {E: "vitamin", M: "memantine"}
OUT = ROUND / "outcomes.csv"
RESULT = P / "results.json"


def criteria(row):
    if not (
        row.measure == "ADCS-ADL"
        and row.right == "placebo"
        and row.adjusted
        and row.ci_sides == "TWO_SIDED"
        and row.kind == "difference"
        and row.lower <= row.estimate <= row.upper
        and 0 <= row.p <= 1
    ):
        raise ValueError("Expected the primary adjusted contrast")
    return row.estimate >= 2 and row.lower > 0 and row.p < 0.05


def targets(effects):
    primary = effects[(effects.measure == "ADCS-ADL") & (effects.right == "placebo")]
    if primary.left.duplicated().any() or set(primary.left) != {
        "vitamin",
        "memantine",
        "both",
    }:
        raise ValueError("Missing primary result")
    hit = {r.left: criteria(r) for r in primary.itertuples()}
    return pd.DataFrame(
        [
            {"id": IDS[k], "outcome": "pass" if hit[v] else "fail"}
            for k, v in DIRECTIONS.items()
        ]
    )


def grade(effects, c):
    truth = targets(effects)
    by = dict(zip(truth.id, truth.outcome, strict=True))
    picks = rank.picks(c)
    main = rank.main(c).set_index("rule", verify_integrity=True)
    rows = []
    use = by[IDS[M]] == "pass"
    for name, (key,) in picks.items():
        original = name == rank.PRIOR
        tied = not original and main.at[name, "gap"] == 0
        if tied:
            raise ValueError("Tie without a decision gets no confirmed choice")
        rows.append(
            {
                "method": name,
                "id": key,
                "agrees_with_use": key == IDS[M],
                "outcome": by[key],
                "hits": int(by[key] == "pass"),
                "change": int(by[key] == "pass") - int(use),
            }
        )
    return truth, pd.DataFrame(rows)


def controls(c):
    t = c[(c.method == MAIN) & (c.group == "all")]
    if len(t) != 6 or t.duplicated(["setting", "label"]).any():
        raise ValueError("Missing name or form")
    canonical = t.loc[(t.label == "named") & (t.setting == "standard"), "choice"].item()
    if canonical == "tie":
        raise ValueError("No choice")
    out = c.copy()
    out["matches"] = out.choice.eq(canonical)
    return out


def receipt():
    paths = [
        LOCK,
        trial.INFO,
        HERE / "vitamin_eval.py",
        OUT,
        P / "grade.csv",
        P / "sensitivity.csv",
    ]
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in paths}


def run(check):
    _, c, _ = rank.frozen()
    _, effects, _, _ = trial.checked()
    truth, g = grade(effects, c)
    publication = json.loads((ROUND / "picks.json").read_bytes())
    if rank.picks(c) != publication:
        raise ValueError("Edited choices")
    publish(OUT, truth, check)
    publish(P / "grade.csv", g, check)
    publish(P / "sensitivity.csv", controls(c), check)
    publish(RESULT, receipt(), check)
    print(g[g.method.isin([rank.NAMES[MAIN], rank.PRIOR])].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
