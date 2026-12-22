"""Lock pairwise choices and rank stability without consuming survey outcomes."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_infer as inf
    import second_gene_rank as r
    from blood_pressure_infer import (
        HERE,
        PROFILES,
        TYPES,
        D,
        P,
        panel,
        publish,
        read,
        stamp,
    )
require_local(inf, panel, r, r.daily)
LOCK = P / "rank.json"
EPS = 1e-12
PRIMARY = (panel.PRIOR, "lisinopril")
PAIRS = tuple(itertools.combinations(panel.SURVEY, 2))
METHODS = (
    "balanced",
    "adjusted",
    "positive",
    "negative",
    "uncached",
    "odd",
    "even",
) + (TYPES if D == "osteo" else ())
FILES = ("scores", "calls", "stability", "check_scores")
IDS = ["key", "parent", "drug", "level", "tag"]


def scores(x, t, v):
    if (
        not x.key.is_unique
        or set(t) != set(TYPES)
        or set(v) != set(TYPES)
        or not all(u.index.equals(t[TYPES[0]].index) for u in t.values())
    ):
        raise ValueError("Changed tissue panel")
    result = x[IDS].reset_index(drop=True).copy()
    parts = {}
    for tissue in TYPES:
        # Use the exact decoder that generated earlier two-position scores.
        block = r.scores(["blank", *x.key], t[tissue], v[tissue])
        if list(block.parent) != list(x.key):
            raise ValueError("Prompt order")
        parts[tissue] = (-1 if tissue == "formation" else 1) * block.drop(
            columns="parent"
        )
    combined = sum(parts.values()) / len(parts)
    for state in PROFILES:
        for kind in METHODS:
            result[state + "_" + kind] = (
                parts[kind]["balanced_" + state]
                if kind in TYPES
                else combined[kind + "_" + state]
            )
    if (
        not np.isfinite(result.drop(columns=IDS)).all().all()
        or (np.abs(result.drop(columns=IDS)) > 1 + EPS).any().any()
    ):
        raise ValueError("Invalid similarity")
    return result


def verify_prior(current):
    # Only compare the exact named form at 1 micromolar.
    if D == "osteo":
        with local_imports():
            import pressure_rank as earlier
        require_local(earlier)
        base = read(earlier.P / "scores.csv").set_index("key")
    else:
        keys, t, v = inf.f.frozen()
        base = r.scores(keys, t, v).set_index("parent")
    current = current[(current.level == 1000) & (current.tag == "named")].set_index(
        "parent", verify_integrity=True
    )
    common = sorted(set(current.index) & set(base.index))
    checks = []
    for key in common:
        for profile in PROFILES:
            for k in METHODS:
                name = profile + "_" + k
                prior = (
                    profile + "_" + ("joint" if k == "balanced" else k)
                    if D == "osteo"
                    else k + "_" + profile
                )
                x, y = current.at[key, name], base.at[key, prior]
                if not abs(x - y) <= EPS:
                    raise ValueError("Did not reproduce an earlier decision input")
                checks.append(
                    {
                        "parent": key,
                        "drug": current.at[key, "drug"],
                        "profile": profile,
                        "method": k,
                        "value": x,
                        "prior": y,
                        "gap": x - y,
                    }
                )
    return checks


def ranked(x):
    if (
        len(x) != 72
        or set(x.parent) != set(panel.IDS)
        or set(x.drug) != set(panel.IDS.values())
        or list(x.parent.map(panel.IDS)) != list(x.drug)
        or set(x.level) != set(panel.LEVELS)
        or set(x.tag) != set(panel.TAGS)
        or x.duplicated(["drug", "level", "tag"]).any()
    ):
        raise ValueError("Check complete input variants")
    rows = []
    for (level, tag), g in x.groupby(["level", "tag"], sort=False):
        for p, k in itertools.product(PROFILES, METHODS):
            score = g.set_index("drug")[p + "_" + k]
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite response")
            for name, value in score.items():
                peers = score.loc[list(panel.SURVEY)]
                rows.append(
                    {
                        "level": level,
                        "tag": tag,
                        "profile": p,
                        "method": k,
                        "drug": name,
                        "score": value,
                        "rank": 1 + int((score > value + EPS).sum()),
                        "survey_rank": 1 + int((peers > value + EPS).sum())
                        if name in peers
                        else "",
                    }
                )
    return pd.DataFrame(rows)


def winner(first, second, diff):
    if not np.isfinite(diff) or first == second:
        raise ValueError("Invalid pair")
    return "tie" if abs(diff) <= EPS else first if diff > 0 else second


def calls(ranks):
    if ranks.duplicated(["level", "tag", "profile", "method", "drug"]).any():
        raise ValueError("Unexpected repeats")
    pairs = tuple(itertools.combinations(sorted(panel.IDS.values()), 2))
    for group, q in ranks.groupby(["level", "tag", "profile", "method"], sort=False):
        score = q.set_index("drug").score
        if set(score.index) != set(panel.IDS.values()):
            raise ValueError("Incomplete comparison")
        for first, second in pairs:
            diff = score[first] - score[second]
            yield dict(
                zip(("level", "tag", "profile", "method"), group, strict=True)
            ) | {
                "first": first,
                "second": second,
                "diff": diff,
                "pick": winner(first, second, diff),
                "survey": (first, second) in PAIRS,
                "primary": {first, second} == set(PRIMARY),
            }


def agreement(pairs):
    for group, q in pairs.groupby(["profile", "method", "first", "second"], sort=False):
        if (
            set(zip(q.level, q.tag, strict=True))
            != set(itertools.product(panel.LEVELS, panel.TAGS))
            or len(q) != 6
        ):
            raise ValueError("Expected all variants")
        main = q[(q.level == 1000) & (q.tag == "named")].pick.item()
        neutral = q[(q.level == 1000) & (q.tag == "neutral")].pick.item()
        yield dict(
            zip(("profile", "method", "first", "second"), group, strict=True)
        ) | {
            "main": main,
            "neutral": neutral,
            "agreement": int((q.pick == main).sum()),
            "ties": int((q.pick == "tie").sum()),
            "stable": bool(main != "tie" and q.pick.eq(main).all()),
            "primary": bool(q.primary.all()),
            "survey": bool(q.survey.all()),
        }


def metadata():
    components = [
        inf.RECEIPT,
        HERE / "second_gene_rank.py",
        HERE / "everyday_rank.py",
        HERE / "blood_pressure_rank.py",
        *(P / (k + ".csv") for k in FILES),
    ]
    if D == "osteo":
        components.extend([HERE / "pressure_rank.py", HERE / "pressure/scores.csv"])
    return {
        "held": D,
        "primary": PRIMARY,
        "files": {str(k.relative_to(HERE)): stamp(k) for k in components},
    }


def frozen():
    if json.loads(LOCK.read_bytes()) != json.loads(json.dumps(metadata())):
        raise ValueError("Change since ranking")
    return {k: read(P / (k + ".csv")) for k in FILES}


def run(check):
    x, t, v = inf.frozen()
    wide = scores(x, t, v)
    prior = verify_prior(wide)
    ranks = ranked(wide)
    pair = pd.DataFrame(calls(ranks))
    stable = pd.DataFrame(agreement(pair))
    if len(prior) != {"osteo": 5, "copd": 1, "alz": 0}[D] * len(PROFILES) * len(
        METHODS
    ):
        raise ValueError("Check old treatment panel")
    if (
        len(stable) != len(METHODS) * len(PROFILES) * 66
        or len(pair) != len(stable) * 6
        or pair.survey.sum() != len(stable) / 66 * 6 * 15
    ):
        raise ValueError("Missing pair")
    out = {
        "scores": ranks,
        "calls": pair,
        "stability": stable,
        "check_scores": pd.DataFrame(
            prior,
            columns=["parent", "drug", "profile", "method", "value", "prior", "gap"],
        ),
    }
    for k in FILES:
        publish(P / (k + ".csv"), out[k], check)
    publish(LOCK, metadata(), check)
    frozen()
    print(D, len(pair), "calls", len(prior), "repeated scores")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
