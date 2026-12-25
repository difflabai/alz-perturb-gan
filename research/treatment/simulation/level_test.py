"""Evaluate the concentration lock against separate tissue and lower RNA measurements."""

import argparse
import json
import sys
from pathlib import Path

import external
import levels
import numpy as np
import pandas as pd
import screen as s
from levels import ROOT
from response import REPS
from scipy.stats import hypergeom


def references(source, other, genes):
    if not s.BONE:
        yield from external.cohorts(source, other, genes)
        return
    sys.path.insert(0, str(s.V17))
    import inputs

    inputs.cohorts.DATA = other
    x, meta = inputs.cohorts.external_osteoclast()
    if not x.index.equals(meta.index) or set(meta["cell type"]) != {
        "OC-like cells",
        "PBMC",
    }:
        raise ValueError("Different groups")
    common = genes.intersection(x.columns, sort=False)
    y = meta["cell type"].eq("OC-like cells").to_numpy(int)
    if len(common) < 0.85 * len(genes) or list(np.bincount(y)) != [8, 8]:
        raise ValueError("Different osteoclast coverage")
    yield "GSE225974", True, len(x), common, external.contrast(x[common], y)


def directions(lincs, choice, panel, verified):
    result = {}
    for phase in ("high", "low"):
        expected = levels.verify(phase)
        v = levels.read_responses(
            lincs, choice[phase], panel, verified or phase == "low"
        )
        if s.signature(v) != expected:
            raise ValueError("Different cell line responses")
        result[phase] = v
    return result


def growth(panel):
    measured = s.read(
        s.BASE / "extended/concentrations.csv.gz",
        usecols=["key", "pert_dose", "growth"],
    )
    measured = measured.set_index(["key", "pert_dose"], verify_integrity=True)
    checks = {}
    for phase in ("high", "low"):
        mid = pd.MultiIndex.from_arrays([panel.index, panel[phase]])
        checks[phase] = measured.growth.reindex(mid).fillna("unknown").to_numpy()
    values = pd.DataFrame(checks, index=panel.index)
    if not np.isin(values.to_numpy(), ["warning", "clear", "unknown"]).all():
        raise ValueError("Unknown growth code")
    return np.select(
        [values.eq("warning").any(axis=1), values.eq("clear").all(axis=1)],
        ["warning", "clear"],
        default="unknown",
    )


def scores(ref, directions, keep, panel):
    vals = [
        s.unit(directions[k].loc[panel.index, keep].to_numpy()) for k in ("high", "low")
    ]
    return ref @ vals[0].T, ref @ vals[1].T


def agreement(a, b, c):
    # Each (replicate, medicine) must meet the rule on every external platform.
    return (a > 0.05) & (b > 0.05) & (c > 0)


def compare(config, panel, responses, genes):
    high, low = [
        s.read(ROOT / k / "ranks.csv")
        .set_index("key", verify_integrity=True)
        .loc[panel.index]
        for k in ("high", "low")
    ]
    if not high.inchikey.equals(low.inchikey):
        raise ValueError("Different parent sets")
    x, y = [s.unit(responses[k][genes].to_numpy()) for k in ("high", "low")]
    pair = x @ y.T
    same = pair.diagonal()
    unrelated = panel.inchikey.str[:14].to_numpy()
    other = unrelated[:, None] != unrelated[None, :]
    wrong = (pair * other).sum(1) / other.sum(1)
    summary = high[
        ["name", "inchikey", "limit", "high", "low", "main_hold", "lower_hold"]
    ].copy()
    summary["pair_cosine"] = same
    summary["mismatched"] = wrong
    summary["growth_check"] = growth(panel)
    summary["identity_hold"] = summary[["main_hold", "lower_hold"]].gt(0).any(axis=1)
    cols = [
        "particles",
        "particles_rank",
        "mean_rank",
        "small",
        "large",
        "positive_fits",
    ]
    for phase, t in zip(("high", "low"), (high, low), strict=True):
        summary = summary.join(t[cols].add_prefix(phase + "_"))
    summary["closer_both"] = (high.particles > 0) & (low.particles > 0)
    summary["all_steps"] = (
        summary.closer_both
        & (high[["small", "large"]] > 0).all(axis=1)
        & (low[["small", "large"]] > 0).all(axis=1)
    )
    hits = np.ones((REPS + 1, len(panel)), dtype=bool)
    robust = np.ones(len(panel), dtype=bool)
    frames = []
    for study, primary, n, keep, reference in references(
        config.source, config.other, genes
    ):
        a, b = scores(reference, responses, keep, panel)
        good = agreement(a, b, same)
        result = pd.DataFrame(
            {
                "cohort": study,
                "primary": primary,
                "samples": n,
                "genes": len(keep),
                "key": panel.index,
                "agreement": good[0],
            }
        )
        for name, cosine in (("high", a), ("low", b)):
            lo, hi = np.quantile(cosine[1:], [0.025, 0.975], axis=0)
            result[name + "_cosine"] = cosine[0]
            result[name + "_lower"] = lo
            result[name + "_upper"] = hi
            if primary:
                robust &= lo > 0
        frames.append(result)
        if primary:
            hits &= good
    external_data = pd.concat(frames, ignore_index=True)
    if external_data[external_data.primary].cohort.nunique() != (
        2 if s.STUDY == "copd" else 1
    ):
        raise ValueError("Missing tissue reference")
    summary["rna_agreement"] = hits[0]
    summary["external_lower_positive"] = robust
    summary["all_checks"] = (
        summary.rna_agreement
        & robust
        & summary.all_steps
        & summary.growth_check.eq("clear")
        & ~summary.identity_hold
    )
    return summary.sort_values("high_particles_rank"), external_data, hits


def evaluate(panel, summary, hits):
    lists = json.loads((ROOT / "high/picks.json").read_text())
    comparisons = []
    k = levels.BUDGET
    counts = {}
    for m, keys in lists.items():
        z = pd.Index(panel.inchikey).get_indexer(keys)
        if len(set(z)) != k or min(z) < 0:
            raise ValueError("Invalid shortlist")
        counts[m] = hits[:, z].sum(axis=1)
    by_id = summary.set_index("inchikey", verify_integrity=True)
    ctrl = counts[s.METHODS["mean"]]
    for name, idx in lists.items():
        a = by_id.loc[idx]
        gain = counts[name] - ctrl
        lo, hi = np.quantile(gain[1:], [0.025, 0.975])
        n = int(a.rna_agreement.sum())
        if n != counts[name][0]:
            raise ValueError("Wrong score order")
        comparisons.append(
            {
                "method": name,
                "n": len(panel),
                "budget": k,
                "hits": n,
                "unknown": 0,
                "overlap_mean": len(set(idx) & set(lists[s.METHODS["mean"]])),
                "random_at_least": hypergeom.sf(
                    n - 1, len(panel), int(hits[0].sum()), k
                ),
                "gain": gain[0],
                "gain_lower": lo,
                "gain_upper": hi,
                "share_beating_mean": np.mean(gain[1:] > 0),
                "closer_at_both": a.closer_both.sum(),
                "all_steps": a.all_steps.sum(),
                "warnings": a.growth_check.eq("warning").sum(),
                "growth_missing": a.growth_check.eq("unknown").sum(),
                "cleared": a.all_checks.sum(),
            }
        )
    scores = pd.DataFrame(comparisons)
    pg = scores.iloc[0]
    if pg.method != s.METHODS["particles"]:
        raise ValueError("Missing simulation")
    better = (
        pg.hits >= 2 and pg.hits > ctrl[0] and pg.hits > counts[s.METHODS["reverse"]][0]
    )
    result = {
        "registry": levels.LIBRARY,
        "eligible": len(panel),
        "higher_closer": int(summary.high_particles.gt(0).sum()),
        "lower_closer": int(summary.low_particles.gt(0).sum()),
        "closer_both": int(summary.closer_both.sum()),
        "all_steps": int(summary.all_steps.sum()),
        "rna_agreement": int(summary.rna_agreement.sum()),
        "higher_lower_cosine": round(float(summary.pair_cosine.mean()), 9),
        "mismatched_cosine": round(float(summary.mismatched.mean()), 9),
        "better_than_mismatch": int((summary.pair_cosine > summary.mismatched).sum()),
        "cleared": int(summary.all_checks.sum()),
        "promote": bool(better and pg.share_beating_mean >= 0.95 and pg.cleared >= 1),
    }
    return scores, result


def main(args):
    _, panel, choice = levels.library()
    responses = directions(args.lincs, choice, panel, args.verified_archive)
    genes = pd.Index(s.read(ROOT / "high/genes.csv").gene)
    if not genes.equals(pd.Index(s.read(ROOT / "low/genes.csv").gene)):
        raise ValueError("Different tissue genes")
    summary, study, hits = compare(args, panel, responses, genes)
    methods, decision = evaluate(panel, summary, hits)
    for name, t in (
        ("external", study),
        ("paired", summary.reset_index()),
        ("methods", methods),
    ):
        s.save(ROOT / (name + ".csv"), t.round(9), args.check)
    s.save(ROOT / "decision.json", decision, args.check)
    print(json.dumps(decision))
    print(methods.to_string(index=False))
    print(
        summary.head(3)[
            ["name", "low_particles", "rna_agreement", "growth_check"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "other", "lincs"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--verified-archive", action="store_true")
    ap.add_argument("--check", action="store_true")
    main(ap.parse_args())
