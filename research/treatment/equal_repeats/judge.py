"""Read and score locked model lists on the same drugs and plate budget."""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from fit import PRIMARY, REPAIR
from sampling import HERE, HIGH, STUDY, K, cuts, emit, read, verify

sys.path.insert(0, str(HERE.parent / "other_times"))
from compare import interval, resample

RESERVE = [PRIMARY, PRIMARY + " repeat"]


def methods():
    verify("PICKS.sha256")
    t = read("predictions.csv.gz")
    choose = read("picks.csv").set_index("method")
    old = json.loads((HERE / "../shared_tests/lists.json").read_text())[HIGH]
    if len(old) != 33 or not t.key.is_monotonic_increasing or not t.key.is_unique:
        raise ValueError("Roster")
    for m in t.columns[3:]:
        keys = t.sort_values(m, ascending=False, kind="stable").head(K).key
        if "|".join(keys) != choose.loc[m, "keys"] or (
            m in old and old[m] != list(keys)
        ):
            raise ValueError("Ranking mismatch " + m)
    return t


def controls(results):
    return [k for k in results if not k.startswith((PRIMARY, REPAIR))]


def effects(results, top, omit):
    control = controls(results)
    best = np.max([results[k] for k in control], axis=0)
    strongest = "|".join(
        k for k in control if np.isclose(results[k][0], best[0], atol=1e-12, rtol=1e-12)
    )
    out = []
    for rule in [
        k
        for k in results
        if k.startswith((PRIMARY, REPAIR))
        or k in ("Two plates regression", "ParticleGAN", "ParticleGAN repeat")
    ]:
        for target in [*control, "best control"]:
            if target == rule:
                continue
            ref = best if target == "best control" else results[target]
            shared = len(set(top[rule]) & set(top[target])) if target in top else np.nan
            out.append(
                dict(
                    method=rule,
                    reference=target,
                    strongest=strongest,
                    shared=shared,
                    omitted=omit,
                    **interval(results[rule] - ref),
                )
            )
    choices = (
        RESERVE
        if set(RESERVE) <= set(results)
        else [m if m in results else m.replace(PRIMARY, REPAIR) for m in RESERVE]
    )
    if set(choices) <= set(results):
        out.append(
            dict(
                method="weaker final run"
                if choices == RESERVE
                else "weaker with diagnostic",
                reference="best control",
                strongest=strongest,
                shared=np.nan,
                omitted=omit,
                **interval(np.minimum(results[choices[0]], results[choices[1]]) - best),
            )
        )
    return pd.DataFrame(out)


def earlier(check):
    score = read("earlier_scores.csv.gz")
    obs = read("../other_times/observed.csv")
    if not score.key.equals(obs.key):
        raise ValueError("Timing roster")
    baseline = read("../other_times/predictions.csv.gz")
    outcomes = obs.direct.to_numpy()
    for m in score.columns[3:]:
        if m in baseline:
            raise ValueError("Name collision")
    combined = baseline.merge(score, on=["key", "name", "family"], validate="1:1")
    if not combined.key.equals(obs.key):
        raise ValueError("Timing order")
    values, top, drop = resample(combined, outcomes)
    controls = [
        m for m in baseline.columns[3:] if not m.startswith("Timing ParticleGAN")
    ]
    best = np.max([values[m] for m in controls], axis=0)
    out = []
    for m in score.columns[3:]:
        sample = obs.iloc[top[m]]
        pos = sample.direct.gt(cuts()["direct"])
        out.append(
            dict(
                method=m,
                picks="|".join(sample.name),
                mean=values[m][0],
                hits=pos.sum(),
                split_hits=(
                    pos
                    & sample["first"].gt(cuts()["direct"])
                    & sample.later_direct.gt(cuts()["direct"])
                ).sum(),
                growth_warning=(pos & sample.growth.eq("warning")).sum(),
                clear=(pos & sample.growth.eq("clear")).sum(),
                missing=(pos & sample.growth.eq("unknown")).sum(),
                omitted=drop,
                **{"difference_" + k: v for k, v in interval(values[m] - best).items()},
            )
        )
    emit("earlier_check.csv", pd.DataFrame(out), check)


def compare(panel, x, y):
    if len(y) < K:
        raise ValueError("Too few")
    results, top, omit = resample(x, y.low.to_numpy())
    effects_table = effects(results, top, omit)
    choices = []
    lists = []
    for m, k in top.items():
        v = y.iloc[k]
        item = dict(
            panel=panel,
            method=m,
            test=len(y),
            families=y.family.nunique(),
            omitted=omit,
            **interval(results[m]),
        )
        item.update(
            expected_hits=v.two.sum(),
            expected_pg=v.pg_two.sum(),
            expected_clear=(v.two * v.growth_clear).sum(),
            expected_adjusted=v.adj_two.sum(min_count=1),
            adjusted_known=v.adj_two.notna().sum(),
            hits_any=v.two_strong.sum(),
            projects=v.projects.ge(2).sum(),
            two_projects=v.two_projects.sum(),
            all_hits=v.strict_hit.sum(),
            split=v.split_hit.sum(),
            paired_growth=(v.two_strong & v.growth_clear).sum(),
            warnings=(v.two_strong & v.growth_warning).sum(),
            unknown=(v.two_strong & v.growth.eq("unknown")).sum(),
            across_with_growth=(v.two_projects & v.growth_clear).sum(),
            within=v.within.sum(),
            supported=v.support.sum(),
            within_supported=(v.support & v.within).sum(),
            primary_run=int(m in RESERVE),
            diagnostic=int(m.startswith(REPAIR)),
        )
        twins = [k2 for k2 in controls(results) if set(top[k2]) == set(k) and k2 != m]
        item["same_as"] = "|".join(twins)
        lists.append(item)
        for position, idx in enumerate(k, 1):
            r = y.iloc[idx]
            choices.append(
                {
                    "panel": panel,
                    "method": m,
                    "position": position,
                    "key": r.key,
                    "name": r["name"],
                    "family": r.family,
                    "score": x[m].iloc[idx],
                    "level": r.pert_dose,
                    "plates": r.n,
                    "positive": r.positive,
                    "pg_positive": r.pg_positive,
                    "projects": r.projects,
                    "with_positive": r.project_count,
                    "low": r.low,
                    "two": r.two,
                    "pg_two": r.pg_two,
                    "growth": r.growth,
                    "within": r.within,
                    "support": r.support,
                }
            )
    wins = effects_table[effects_table.method.eq("weaker final run")]
    stats = {
        "panel": panel,
        "n": len(y),
        "families": y.family.nunique(),
        "methods": len(top),
        "controls": len(controls(results)),
        "distinct": len({tuple(sorted(v)) for v in top.values()}),
        "drugs_any_pair": y.two_strong.sum(),
        "expected_per_ten": y.two.mean() * K,
        "unranked_mean": y.low.mean(),
        "paired_growth": (y.two_strong & y.growth_clear).sum(),
        "complete": int(set(RESERVE) <= set(top)),
        "best": effects_table.strongest.iloc[0],
        "advance": int(
            panel == "common"
            and len(wins) == 1
            and wins.iloc[0].low > 0
            and wins.iloc[0]["mean"] > 0
        ),
    }
    return (
        pd.DataFrame(lists),
        pd.DataFrame(choices),
        effects_table.assign(panel=panel),
        pd.DataFrame([stats]),
    )


def run(check):
    score = methods()
    z = read("levels.csv.gz")
    y = score[["key", "name", "family"]].merge(
        z[z.common], on=["key", "name", "family"], how="left", validate="1:1"
    )
    if not y.key.equals(score.key) or y.low.isna().any():
        raise ValueError("Labels")
    tables = []
    # Later restrictions are descriptive. Every method sees the same subset.
    for label, mask in [
        ("common", y.common),
        ("four or more", y.n.ge(4)),
        ("multiple projects", y.projects.ge(2)),
        ("all controls", y.control_complete),
    ]:
        tables.append(
            compare(
                label,
                score[mask].reset_index(drop=True),
                y[mask].reset_index(drop=True),
            )
        )
    for path, parts in zip(
        ["methods.csv", "choices.csv.gz", "comparisons.csv.gz", "decisions.csv"],
        zip(*tables, strict=True),
        strict=True,
    ):
        emit(path, pd.concat(parts, ignore_index=True), check)
    if STUDY == "copd":
        earlier(check)
    print(STUDY, tables[0][3].iloc[0].to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
