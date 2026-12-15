"""Read reserved results only after saving the protocol, predictions and ordered picks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from measurements import HERE, digest, freeze_path, load_panel
from review import flag, followup
from search import (
    AVERAGE,
    BASE,
    CONTROLS,
    DRUG,
    GAUSS,
    PLAIN,
    PRIMARY,
    RANDOM,
    REPEAT,
    SWAP,
    K,
    top,
)

COLUMNS = {
    PRIMARY: "pg_rank",
    REPEAT: "repeat_rank",
    DRUG: "other_rank",
    "Fingerprint": "fingerprint_rank",
    PLAIN: "simple_rank",
    SWAP: "substitute_rank",
}


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def verify():
    record = json.loads((HERE / "freeze.json").read_text())
    for k, h in record["hashes"].items():
        if digest(HERE / k) != h:
            raise ValueError("Changed inputs or predictions")
    area = freeze_path()
    if digest(area / "picks.json") != record["picks_sha256"]:
        raise ValueError("Selection changed")
    picks = json.loads((area / "picks.json").read_text())
    rankings = read(HERE / "rankings.csv")
    listed = rankings[rankings.role == "listed"]
    if (
        set(picks) != set(rankings.columns[4:])
        or not listed.key.is_monotonic_increasing
    ):
        raise ValueError("Method or tie order")
    for name, keys in picks.items():
        if keys != listed.key.iloc[top(listed[name].to_numpy())].tolist():
            raise ValueError("Wrong list for " + name)
    return record, rankings, picks


def adjudicate(record, ranks, folder, reach):
    study = record["study"]
    values = read(folder / "checks.csv")
    u = load_panel()
    t = u[u.role.isin(["listed", "history"])].reset_index(drop=True)
    if not t.key.equals(values.key) or not t.key.equals(ranks.key):
        raise ValueError("Missing or disordered observations")
    result = t.merge(values, on="key", validate="1:1")
    cut = record["cutoff"]
    inputs = read(HERE / "inputs.csv").set_index("key")
    result["threshold"] = cut
    result["other_lines"] = (
        inputs.loc[result.key, ["PC3", "MCF7"]].notna().sum(axis=1).to_numpy()
    )
    result["other"] = ranks[DRUG].where(result.other_lines > 0)
    for value in ["target", "lower", "early", "other"]:
        result[value + "_call"] = flag(result[value], cut)
    for name, field in COLUMNS.items():
        result[field] = (
            ranks.groupby("role")[name]
            .rank(method="first", ascending=False)
            .astype(int)
        )
    result, levels = followup(study, reach, result, cut)
    return result, levels


def resample(ranks, t, n=5000):
    """Conditional on the fits. Resample all held families together and rerank each sample."""
    if not ranks.key.equals(t.key):
        raise ValueError("Mismatched bootstrap sample")
    family, unique = pd.factorize(t.family, sort=True)
    rng = np.random.default_rng(12152026)
    counts = rng.multinomial(
        len(unique), np.repeat(1 / len(unique), len(unique)), size=n
    ).astype(np.int16)
    hits = t.target_call.eq("pass").to_numpy(int)
    for name in ranks.columns[4:]:
        order = top(ranks[name].to_numpy(), len(t))
        multiplicity = counts[:, family[order]]
        positions = multiplicity.cumsum(axis=1, dtype=np.int32)
        if positions[:, -1].min() < K:
            raise ValueError("Insufficient families")
        included = np.clip(K - (positions - multiplicity), 0, multiplicity)
        yield name, included @ hits[order]


def comparisons(ranks, results, picks):
    cond = ranks.role == "listed"
    r = ranks[cond].reset_index(drop=True)
    t = results[results.role == "listed"].reset_index(drop=True)
    if not r.key.equals(t.key):
        raise ValueError("Missing ranked drug")
    sample = dict(resample(r, t))
    called = t.target_call.ne("unknown").to_numpy()
    hits = (t.target_call == "pass").to_numpy()
    records = []
    for name, keys in picks.items():
        use = t.key.isin(keys)
        h = hits[use].sum()
        lower = use & t.lower_call.eq("pass")
        rec = {
            "method": name,
            "hits": h,
            "unknown": sum(~called[use]),
            "budget": K,
            "missed": hits.sum() - h,
            "families": t[use].family.nunique(),
            "lower_measured": (use & t.lower.notna()).sum(),
            "two_doses": (lower & hits).sum(),
            "early_measured": (use & t.early.notna()).sum(),
            "two_times": (use & t.two_times.eq("pass")).sum(),
            "growth_warnings_10": (use & t.growth_10.eq("warning")).sum(),
            "within_peak": (use & t.pair.eq("pass")).sum(),
            "both_clear": (use & t.exposure.eq("both clear")).sum(),
            "average_precision": average_precision_score(
                hits[called], r.loc[called, name]
            ),
        }
        for ref, label in [(PRIMARY, "first"), (REPEAT, "repeat")]:
            rec[label + "_shared"] = len(set(keys) & set(picks[ref]))
            diff = sample[ref] - sample[name]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            rec[label + "_minus_rule_low"] = lo
            rec[label + "_minus_rule_high"] = hi
        records.append(rec)
    return pd.DataFrame(records)


def summary(t, scores, record):
    t = t[t.role == "listed"]
    by = scores.set_index("method")
    controls = sorted(
        set(CONTROLS)
        | {s + " repeat" for s in [AVERAGE, GAUSS, RANDOM, SWAP]}
        | set(BASE)
        | set(scores.method.iloc[:16])
    )
    best = by.loc[controls].hits.max()
    leaders = [k for k in controls if by.loc[k, "hits"] == best]
    margin = min(by.loc[[PRIMARY, REPEAT], "hits"]) - best
    bounds = (
        by.loc[leaders, ["first_minus_rule_low", "repeat_minus_rule_low"]].min().min()
    )
    success = (
        margin >= 2
        and bounds > 0
        and set(record["example_order"].values()) == {"original"}
    )
    return {
        "study": record["study"],
        "listed": len(t),
        "families": t.family.nunique(),
        "prior_rna": int(t.prior_rna.sum()),
        "prior_tau": int(t.prior_tau.sum()),
        "observed": int(t.target.notna().sum()),
        "passes": int(t.target_call.eq("pass").sum()),
        "lower_measured": int(t.lower.notna().sum()),
        "two_doses": int(t.two_doses.eq("pass").sum()),
        "early_measured": int(t.early.notna().sum()),
        "two_times": int(t.two_times.eq("pass").sum()),
        "estimated_peak": int(t.unbound.notna().sum()),
        "two_levels_within_peak": int(t.paired_score.notna().sum()),
        "two_passes_within_peak": int(t.pair.eq("pass").sum()),
        "exposure_review": {k: int(n) for k, n in t.exposure.value_counts().items()},
        "first": int(by.loc[PRIMARY, "hits"]),
        "repeat": int(by.loc[REPEAT, "hits"]),
        "common_picks": int(by.loc[REPEAT, "first_shared"]),
        "best_comparator": int(best),
        "comparison_methods": leaders,
        "smallest_advantage": int(margin),
        "smallest_lower_bound": float(bounds),
        "advance_ranker": bool(success),
        "cleared_rna_and_growth_at_peak": int(t.exposure.eq("both clear").sum()),
    }


def main(args):
    record, ranks, picks = verify()
    folder = args.cache / record["study"]
    result, levels = adjudicate(record, ranks, folder, args.reach)
    scores = comparisons(ranks, result, picks)
    stats = summary(result, scores, record)
    for name, frame in [
        ("assays", result),
        ("concentrations", levels),
        ("performance", scores),
    ]:
        frame.to_csv(HERE / (name + ".csv"), index=False, float_format="%.17g")
    stats["checks"] = json.loads((folder / "checks.json").read_text())
    stats["freeze_sha256"] = digest(HERE / "freeze.json")
    (HERE / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    outcomes = result.loc[result.role.eq("listed"), ["key", "target_call"]].copy()
    outcomes.columns = ["id", "outcome"]
    outcomes.to_csv(freeze_path() / "outcomes.csv", index=False)
    print(
        json.dumps(
            {k: v for k, v in stats.items() if k not in ("checks", "freeze_sha256")},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("reach", type=Path)
    main(parser.parse_args())
