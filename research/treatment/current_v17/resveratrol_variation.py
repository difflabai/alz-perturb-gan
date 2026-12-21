"""Post-rank diagnostics on molecule-preserving changes in the exact same prompts."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import resveratrol_score as score
    from resveratrol_score import P, panel, publish
require_local(score, panel)
LOCK = P / "analysis.json"
FILES = [
    "all_scores.csv",
    "contrasts.csv",
    "decision.csv",
    "conflicts.csv",
    "panel_ranks.csv",
    "predictions.json",
    "field_changes.csv",
    "changes_by_prompt.csv",
    "position_checks.csv",
    "variation.csv",
]


def changes(t, d):
    tests = t[t.setting.isin(panel.MAIN) & t.variant.isin(panel.VARIANTS)].copy()
    a = tests.merge(
        d[["key", "state", "tokens"]],
        left_on=["key", "tissue"],
        right_on=["key", "state"],
        validate="m:1",
    )
    # An adjusted score also uses the corresponding reference prompt.
    i = ["method", "setting", "form"]
    if (
        len(a) != len(score.METHODS) * 32
        or a.duplicated(i + ["variant"]).any()
        or len(tests) != len(a)
    ):
        raise ValueError("Missing test")
    original = a[a.variant.eq("original")][
        i + ["tokens", "rank_min", "rank_max", "score"]
    ]
    b = a[~a.variant.eq("original")].merge(
        original, on=i, suffixes=("", "_original"), validate="m:1"
    )
    if (
        len(b) != 144
        or not (
            b.rank_min.eq(b.rank_max) & b.rank_min_original.eq(b.rank_max_original)
        ).all()
    ):
        raise ValueError("Unexpected ties")
    b["token_change"] = b.tokens - b.tokens_original
    b["rank_change"] = b.rank_min - b.rank_min_original
    np.testing.assert_allclose(
        b.vs_original, b.score - b.score_original, atol=1e-14, rtol=0
    )
    b["absolute"] = b.vs_original.abs()
    b["decreased"] = b.vs_original.lt(0)
    b["increased"] = b.vs_original.gt(0)
    b["out"] = b.rank_min.gt(5) & b.rank_min_original.le(5)
    b["entered"] = b.rank_min.le(5) & b.rank_min_original.gt(5)
    return b


def summarize(b):
    a = (
        b.groupby(["method", "variant"], sort=True)
        .agg(
            pairs=("key", "size"),
            decreased=("decreased", "sum"),
            increased=("increased", "sum"),
            entered=("entered", "sum"),
            exited=("out", "sum"),
            mean_abs=("absolute", "mean"),
            median_abs=("absolute", "median"),
            worst=("absolute", "max"),
            min_tokens=("token_change", "min"),
            max_tokens=("token_change", "max"),
            median_rank_shift=("rank_change", "median"),
            min_shift=("rank_change", "min"),
            max_shift=("rank_change", "max"),
        )
        .reset_index()
    )
    if len(a) != 18 or not a.pairs.eq(8).all():
        raise ValueError("Missing setting")
    return a


def positions(raw):
    chosen = raw[raw.setting.isin(panel.MAIN) & raw.variant.isin(panel.VARIANTS)]
    out = []
    for method in [
        "balanced",
        "positive",
        "negative",
        "odd",
        "even",
        "uncached",
        "adjusted",
    ]:
        for state in score.model.TISSUE:
            name = method + "_" + state
            a = chosen.pivot(index=["setting", "variant"], columns="form", values=name)
            if a.shape != (8, 4) or not np.isfinite(a.to_numpy()).all():
                raise ValueError("Incomplete position")
            for setting in panel.MAIN:
                x = a.loc[setting].loc[panel.VARIANTS]
                for form in panel.FORM[1:]:
                    y = x[form] - x.parent
                    out.append(
                        dict(
                            method=name,
                            form=form,
                            setting=setting,
                            **y.to_dict(),
                            ahead=(y > 0).sum(),
                            min_gap=y.min(),
                            max_gap=y.max(),
                            switches=((y > 0) != (y.original > 0)).sum(),
                        )
                    )
    return pd.DataFrame(out)


def receipt():
    return {
        "locked": "552545197b59c230a4a06d97f87d44163a04d6a3",
        "files": score.inference.inf.fingerprints(
            [P / name for name in FILES]
            + [P.parent / "resveratrol_score.py", P.parent / "resveratrol_variation.py"]
        ),
    }


def run(check):
    r = panel.read
    p = panel.frozen()
    t = r(P / "panel_ranks.csv")
    b = changes(t, r(P / "diagnostics.csv"))
    a = summarize(b)
    z = positions(p.merge(r(P / "all_scores.csv"), on="key", validate="1:1"))
    v = t[
        t.variant.eq("original")
        & t.setting.isin(["2nM", "10nM", "20nM", "40nM", "csf", "low", "high", "model"])
    ]
    bands = []
    for (method, form), q in v.groupby(["method", "form"]):
        s = q.set_index("setting", verify_integrity=True).score
        row = {"method": method, "form": form}
        for lab, k in [
            ("common", ["2nM", "10nM", "20nM", "40nM"]),
            ("reported", ["low", "csf", "high"]),
        ]:
            row[lab] = np.ptp(s.loc[k].to_numpy())
        row["model_to_mean"] = s.csf - s.model
        for variant in panel.VARIANTS[1:]:
            diff = b[(b.method == method) & (b.form == form) & (b.variant == variant)]
            if len(diff) != 2:
                raise ValueError("Wrong variants")
            row[variant] = diff.absolute.max()
        bands.append(row)
    for key, out in [
        ("field_changes", a),
        ("changes_by_prompt", b),
        ("position_checks", z),
        ("variation", pd.DataFrame(bands)),
    ]:
        publish(P / (key + ".csv"), out, check)
    publish(LOCK, receipt(), check)
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Different analysis")
    print(a[a.method == score.MAIN].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
