"""Compare each precommitted blood pressure choice with the matching survey pair."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_meps as h
require_local(h)
r = h.rank
P, HERE, D, publish, stamp = h.P, h.HERE, h.D, h.publish, h.stamp
KEY = ["first", "second"]
VARIANT = ["level", "tag"]
RULE = ["profile", "method"]
STATES = ("agrees", "opposes", "model tie", "survey tie", "unavailable")
CONTROL = ("users", "prior")
MAIN = ("generated", "balanced")
OUT = ("compared", "accuracy", "changes", "selections", "controls")


def compare(pair, pick, value):
    for name in (pick, value):
        if name not in (*pair, "tie", "unknown"):
            raise ValueError("Unknown treatment")
    if "unknown" in (pick, value):
        return "unavailable"
    if value == "tie":
        return "survey tie"
    if pick == "tie":
        return "model tie"
    return "agrees" if pick == value else "opposes"


def merge(calls, outcomes):
    if list(outcomes[KEY].itertuples(index=False, name=None)) != list(r.PAIRS):
        raise ValueError("Survey pairs changed")
    frame = calls[calls.survey].copy()
    if frame.duplicated(RULE + VARIANT + KEY).any():
        raise ValueError("Repeated call")
    groups = set(product(r.PROFILES, r.METHODS, r.panel.LEVELS, r.panel.TAGS))
    if groups != set(frame[RULE + VARIANT].itertuples(index=False, name=None)) or len(
        frame
    ) != len(r.PAIRS) * len(groups):
        raise ValueError("Incomplete calls")
    for q in outcomes.to_dict("records"):
        if (
            h.observed(
                {
                    **q,
                    "difference": float(q["difference"])
                    if q["decision"] == "comparable"
                    else None,
                }
            )
            != q["point"]
        ):
            raise ValueError("Wrong direction")
        if q["supported"] != "unknown" and (
            q["supported"] != q["point"]
            or not q["stable"]
            or float(q["holm"]) >= 0.05
            or float(q["low"]) * float(q["high"]) <= 0
        ):
            raise ValueError("Unsupported finding")
    frame = frame.merge(
        outcomes[KEY + ["decision", "point", "supported", "users"]],
        on=KEY,
        validate="many_to_one",
        how="left",
    )
    key = list(frame[KEY].itertuples(index=False, name=None))
    if not set(key) == set(r.PAIRS) or not np.array_equal(
        frame.primary, [pair == h.PRIMARY for pair in key]
    ):
        raise ValueError("Wrong survey treatment")
    if list(frame.pick) != [
        r.winner(*pair, d) for pair, d in zip(key, frame["diff"], strict=True)
    ]:
        raise ValueError("Wrong model direction")
    for col in ("point", "supported"):
        frame["vs_" + col] = [
            compare(pair, p, y)
            for pair, p, y in zip(key, frame.pick, frame[col], strict=True)
        ]
    return frame


def counts(frame):
    out = {}
    for col in ("point", "supported"):
        choices = frame["vs_" + col]
        if not set(choices) <= set(STATES):
            raise ValueError("Unexpected outcome")
        out.update(
            {col + "_" + k.replace(" ", "_"): int(choices.eq(k).sum()) for k in STATES}
        )
    return out


def summarize(compared):
    cols = RULE + VARIANT
    for key, q in compared.groupby(cols, sort=False):
        if len(q) != 15 or q.primary.sum() != 1:
            raise ValueError("Missing pair")
        z = q[q.primary].iloc[0]
        yield dict(zip(cols, key, strict=True)) | dict(
            pick=z.pick,
            primary_point=z.vs_point,
            primary_supported=z.vs_supported,
            **counts(q),
        )


def controls(outcomes):
    for name in CONTROL:
        for q in outcomes.itertuples():
            if name == "prior" and not q.primary:
                continue
            pair = (q.first, q.second)
            pick = h.panel.PRIOR if name == "prior" else q.users
            yield {
                "rule": name,
                "first": q.first,
                "second": q.second,
                "primary": q.primary,
                "pick": pick,
                "point": q.point,
                "supported": q.supported,
                "vs_point": compare(pair, pick, q.point),
                "vs_supported": compare(pair, pick, q.supported),
            }


def changes(calls, stable):
    # Count changes from the fixed input and between names at the same nominal level.
    for labels, q in calls.groupby(RULE, sort=False):
        profile, method = labels
        for survey in (False, True):
            g = q[q.survey] if survey else q
            sub = stable[(stable.profile == profile) & (stable.method == method)]
            if survey:
                sub = sub[sub.survey]
            wide = g.pivot(index=KEY, columns=VARIANT, values="pick")
            if len(wide) != (15 if survey else 66) or wide.isna().any().any():
                raise ValueError("Incomplete sensitivity test")
            main = wide[1000, "named"]
            keep = wide.eq(main, axis=0).all(axis=1) & main.ne("tie")
            if not keep.equals(sub.set_index(KEY).stable.sort_index()):
                raise ValueError("Stability mismatch")
            same_name = [
                wide[level, "named"].ne(wide[level, "neutral"])
                for level in r.panel.LEVELS
            ]
            changed = np.vstack(same_name)
            yield {
                "profile": profile,
                "method": method,
                "survey": survey,
                "pairs": len(wide),
                "stable": int(keep.sum()),
                "ties": int(wide.eq("tie").any(axis=1).sum()),
                "name_only": int(changed[0].sum()),
                "any_rename": int(changed.any(axis=0).sum()),
                "lower_named": int(
                    (wide[100, "named"].ne(main) | wide[10, "named"].ne(main)).sum()
                ),
                "primary_stable": bool(keep.loc[h.PRIMARY]),
            }


def selections(scores):
    for group, g in scores.groupby(RULE + VARIANT, sort=False):
        subset = g[g.drug.isin(h.SURVEY)]
        main = g[g.drug.isin(h.PRIMARY)]
        if len(g) != 12 or len(subset) != 6 or len(main) != 2:
            raise ValueError("Missing drug")

        def best(t):
            return " | ".join(sorted(t.loc[t.score >= t.score.max() - r.EPS, "drug"]))

        yield dict(zip(RULE + VARIANT, group, strict=True)) | {
            "first_all": best(g),
            "first_six": best(subset),
            "primary": best(main),
        }


def verdict(accuracy, stable, ctrl):
    primary = accuracy[
        (accuracy.level == 1000)
        & (accuracy.tag == "named")
        & (accuracy.method == "balanced")
    ].set_index("profile", verify_integrity=True)
    main = primary.loc["generated"]
    others = primary.drop("generated")
    if set(others.index) != {"projected", "direct"}:
        raise ValueError("Missing tissue comparator")
    fixed = stable[
        (stable.profile == "generated") & (stable.method == "balanced") & stable.survey
    ].iloc[0]
    simple = ctrl[ctrl.primary].set_index("rule", verify_integrity=True)
    if set(simple.index) != set(CONTROL):
        raise ValueError("Missing clinical prior")
    opposed = bool(
        others.primary_supported.eq("opposes").all()
        and simple.at["prior", "vs_supported"] == "opposes"
    )
    meets = bool(
        fixed.primary_stable and main.primary_supported == "agrees" and opposed
    )
    return {
        "primary": h.PRIMARY,
        "choice": main.pick,
        "stable": bool(fixed.primary_stable),
        "assessment": main.primary_supported,
        "point_only": main.primary_point,
        "primary_prior": simple.at["prior", "pick"],
        "larger_group": simple.at["users", "pick"],
        "beats_prior_and_tissues": meets,
        "independent_confirmation": "required",
        "survey_comparable": int(15 - main.point_unavailable),
        "survey_supported": int(15 - main.supported_unavailable),
        "survey_stable": int(fixed.stable),
    }


def grade(pred, obs):
    calls = pred["calls"]
    stable = pd.DataFrame(r.agreement(calls))
    pd.testing.assert_frame_equal(stable, pred["stability"], check_dtype=False)
    compared = merge(calls, obs["results"])
    result = {
        "compared": compared,
        "accuracy": pd.DataFrame(summarize(compared)),
        "changes": pd.DataFrame(changes(calls, stable)),
        "selections": pd.DataFrame(selections(pred["scores"])),
        "controls": pd.DataFrame(controls(obs["results"])),
    }
    return result, verdict(result["accuracy"], result["changes"], result["controls"])


def run(check):
    tables, decision = grade(r.frozen(), h.frozen())
    for k in OUT:
        publish(P / (k + ".csv"), tables[k], check)
    files = [
        HERE / "blood_pressure_eval.py",
        h.RECEIPT,
        r.LOCK,
        *(P / (k + ".csv") for k in OUT),
    ]
    publish(
        P / "evaluation.json",
        {
            "disease": D,
            "decision": decision,
            "files": {str(p.relative_to(HERE)): stamp(p) for p in files},
        },
        check,
    )
    print(D, decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
