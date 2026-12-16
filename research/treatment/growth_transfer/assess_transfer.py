"""Score the two frozen rankings and an exploratory restriction to blood-supported levels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from locked import testid, verify_freeze
from register import ROUNDS
from results_io import KEY, output, read

RAW = ["Highest level", "Lowest PRISM median"]


def collected(which):
    import os

    samples = []
    for study, label in zip(
        ["copd", "osteo", "alz"], ["LUNG", "BONE", "NEURON"], strict=True
    ):
        root = Path(os.environ[label]) / "research/treatment"
        data = read(root / which)
        data["project"] = study
        samples.append(data)
    return pd.concat(samples, ignore_index=True)


def references(check):
    primary = collected("exposure_gaps/current.csv")
    keys = primary[
        ["name", "key", "reference", "free_peak_min_uM", "free_peak_max_uM"]
    ].drop_duplicates()
    if not keys.key.is_unique or len(keys) != 593:
        raise ValueError("Changed blood references")
    keys["peak"] = keys.free_peak_min_uM.where(
        keys.free_peak_min_uM.gt(0) & keys.reference.ne("total upper bound")
    )
    other = collected("media_limits/sources.csv")
    smaller = other.groupby("key").free_min_uM.min()
    keys["lower_reference"] = keys.key.map(smaller).where(keys.peak.notna())
    output("blood.csv", keys.sort_values("key"), check)
    return keys


def observations():
    a = read(Path("answers.csv"))
    if not a.warning.eq(a.ptc.lt(80)).all():
        raise ValueError("Bad external label")
    a["question"] = "NCI and CTRP"
    x = read(Path("sanger_results.csv.gz"))
    s = read(Path("sanger.csv"))
    raw = x[
        x.series.eq(2) & x.control.eq("NC-1") & x.identity.eq("exact") & x.n.ge(100)
    ]
    cols = KEY[:3]
    ext = s[KEY].merge(
        raw[cols + ["ptc", "raw", "n", "A549", "THP1"]],
        on=cols,
        how="left",
        validate="1:1",
    )
    ext = ext.rename(columns={"n": "n_ptc", "A549": "lung_ptc", "THP1": "bone_ptc"})
    ext["warning"] = ext.ptc.lt(80).where(ext.ptc.notna()).astype(float)
    ext["question"] = "Sanger"
    joined = pd.concat([a, ext], ignore_index=True)
    if joined.duplicated(KEY).any():
        raise ValueError("Repeated answers")
    return joined


def unmask(q, obs, ref):
    t = q.merge(obs, on=KEY, validate="1:1", how="left")
    if len(obs) != len(t) or not t.test.eq(t.question).all():
        raise ValueError("Bad link")
    t = t.merge(
        ref[["key", "peak", "lower_reference"]], on="key", validate="m:1", how="left"
    )
    t["within"] = t[["level", "prism_level"]].max(axis=1).le(t.peak)
    t["all_references"] = t[["level", "prism_level"]].max(axis=1).le(t.lower_reference)
    t["id"] = [testid(r) for r in t.to_dict("records")]
    if not t.id.is_unique:
        raise ValueError("Repeated intervention")
    return t


def weights(test):
    return 1 / test.groupby("key").key.transform("size").to_numpy()


def top(df, method):
    work = df.copy()
    if method == RAW[0]:
        score = work.level
    elif method == RAW[1]:
        score = -work["median"]
    else:
        score = work[method]
    work["score"] = score
    work = work.sort_values(
        ["score", "key", "prism_level", "level", "source"],
        ascending=[False, True, True, True, True],
    )
    return work.drop_duplicates("key").head(10)


def label_files(t, check):
    picks = read(Path("picks.csv"))
    tests = []
    for test, folder in ROUNDS.items():
        z = t[t.test.eq(test)]
        assert z.id.is_unique
        dest = Path("../../rounds") / folder
        import json

        frozen = json.loads((dest / "picks.json").read_text())
        for method, group in picks[picks.test.eq(test)].groupby("method"):
            ids = [testid(r) for r in group.to_dict("records")]
            if ids != frozen[method] or ids != top(z, method).id.to_list():
                raise ValueError("Changed pick " + method)
        keep = {e for vs in frozen.values() for e in vs}
        chosen = z[z.id.isin(keep)][["id", "warning"]].copy().sort_values("id")
        if len(chosen) != len(keep):
            raise ValueError("Missing outcomes")
        chosen["outcome"] = chosen.warning.map({1: "pass", 0: "fail"}).fillna("unknown")
        output(str(dest / "outcomes.csv"), chosen[["id", "outcome"]], check)
        tests.extend(keep)
    if len(set(tests)) != len(tests):
        raise ValueError("Duplicate readings")


def scoring(t, methods, fraction, scope):
    known = t[t.warning.notna()].copy()
    w = weights(known)
    results = []
    choices = []
    for name in [*methods, *RAW]:
        selected = top(t, name)
        for i, m in enumerate(selected.to_dict("records"), 1):
            choices.append(
                {
                    "method": name,
                    "rank": i,
                    **{
                        k: m[k]
                        for k in [
                            "key",
                            "name",
                            "family",
                            "test",
                            "source",
                            "level",
                            "prism_level",
                            "median",
                            "ptc",
                            "warning",
                            "score",
                            "n_ptc",
                            "peak",
                            "within",
                            "id",
                        ]
                    },
                }
            )
        u = int(selected.warning.isna().sum())
        hit = int(selected.warning.sum())
        probs = (
            known[name]
            if name not in RAW
            else (known.level if name == RAW[0] else -known["median"])
        )
        results.append(
            {
                "test": t.test.iloc[0],
                "scope": scope,
                "training_percent": fraction,
                "method": name,
                "distinct_drugs": t.key.nunique(),
                "families": t.family.nunique(),
                "levels": len(t),
                "observed": len(known),
                "warnings": int(known.warning.sum()),
                "medicines_with_warning": known[known.warning.eq(1)].key.nunique(),
                "top": len(selected),
                "hits": hit,
                "unknown": u,
                "min_fraction": hit / len(selected),
                "max_fraction": (hit + u) / len(selected),
                "in_blood_range": int(selected.within.sum()),
                "hits_in_range": int(selected.loc[selected.within, "warning"].sum()),
                "brier": np.average((probs - known.warning) ** 2, weights=w)
                if name not in RAW
                else None,
                "average_precision": average_precision_score(
                    known.warning, probs, sample_weight=w
                ),
            }
        )
    return results, choices


def intervals(df, scope):
    t = df[df.warning.notna()]
    families = sorted(t.family.unique())
    ids = pd.Index(families).get_indexer(t.family)
    counts = np.random.default_rng(20261216).multinomial(
        len(families), np.repeat(1 / len(families), len(families)), size=2000
    )
    w = weights(t)
    denom = counts @ np.bincount(ids, weights=w)
    rows = []
    comparisons = [
        (left, right)
        for left in [
            "ParticleGAN repeat",
            "Reordered diagnostic",
            "CellGemma measured",
            "CellGemma generated",
            "Uniform",
            "Curve",
            "Stack",
        ]
        for right in [
            "Best component",
            "Stack without generated",
            "Median",
            "Curve",
            "Uniform",
        ]
        if left != right
    ]
    comparisons.append(("CellGemma generated", "CellGemma measured"))
    for a, b in comparisons:
        change = (t[a] - t.warning) ** 2 - (t[b] - t.warning) ** 2
        values = counts @ np.bincount(ids, weights=w * change) / denom
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append(
            {
                "test": t.test.iloc[0],
                "scope": scope,
                "method": a,
                "comparison": b,
                "drugs": t.key.nunique(),
                "families": len(families),
                "brier_difference": np.average(change, weights=w),
                "lower": lo,
                "upper": hi,
            }
        )
    return rows


def compare(check, collect):
    meta = verify_freeze()
    if collect:
        references(check)
    ref = read(Path("blood.csv"))
    obs = observations()
    rows = []
    pairs = []
    lists = []
    steps = []
    for f in [25, 50, 75, 100]:
        raw = read(Path(f"predictions_{f}.csv.gz"))
        t = unmask(raw, obs, ref)
        methods = list(raw.columns[8:-1])
        if f == 100:
            label_files(t, check)
            output(
                "observations.csv",
                t[
                    [
                        "id",
                        "name",
                        "test",
                        *KEY,
                        "family",
                        "median",
                        "ptc",
                        "net",
                        "n_ptc",
                        "raw",
                        "lung_ptc",
                        "bone_ptc",
                        "warning",
                        "peak",
                        "within",
                        "lower_reference",
                        "all_references",
                    ]
                ],
                check,
            )
        for test, df in t.groupby("test"):
            if len(df) != meta["test"][test]["observations"]:
                raise ValueError("Cohort changed")
            outcomes, chosen = scoring(df, methods, f, "all")
            steps.extend(outcomes)
            if f != 100:
                continue
            lists.extend(dict(scope="all", **r) for r in chosen)
            rows.extend(outcomes)
            pairs.extend(intervals(df, "all"))
            for sub in ["within", "all_references"]:
                use = df[df[sub]]
                if use.key.nunique() < 10:
                    continue
                alt, decisions = scoring(use, methods, f, sub)
                rows.extend(alt)
                pairs.extend(intervals(use, sub))
                lists.extend(dict(scope=sub, **r) for r in decisions)
            print(
                test,
                len(df),
                int(df.warning.sum()),
                "warnings",
                len(df[df.within]),
                "in range",
                flush=True,
            )
    for f, records in [
        ("scores.csv", rows),
        ("paired.csv", pairs),
        ("learning.csv", steps),
        ("rankings.csv.gz", lists),
    ]:
        output(f, pd.DataFrame(records), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    compare(args.check, args.collect)
