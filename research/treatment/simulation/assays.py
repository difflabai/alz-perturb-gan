"""Score only the locked lists. The laboratory data are separate from RNA prediction."""

import argparse
import json

import numpy as np
import pandas as pd
import screen as s
from response import ROOT, bootstrap, interval
from scipy.stats import hypergeom
from simulate import PHASE1, PHASE2, verify


def measurements(panel):
    lab = (
        s.read(s.PANEL / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[panel.index]
    )
    if not lab.external_id.equals(panel.external_id):
        raise ValueError("Different material")
    out = panel[["medicine", "family", "um", "peak_um", "peak_screen"]].copy()
    if s.BONE:
        # Reconcile independently by position rather than guessing signs for nonmembers.
        loc = s.read(s.PANEL / "reported.csv").merge(
            s.read(s.PANEL / "verified.csv")[["location", "key"]],
            on="location",
            validate="one_to_one",
        )
        if len(loc) != 11:
            raise ValueError("Incomplete reference list")
        yes = lab.index.isin(loc.key)
        np.testing.assert_array_equal(yes, lab.reported)
        out["category"] = lab.category
        out["warning"] = "unknown"
    else:
        if s.STUDY == "alz":
            fields = ["worst_tau", "worst_viability"]
            yes = lab.worst_tau.lt(-2) & lab.worst_viability.ge(-1)
            warn = lab.worst_viability.lt(-1)
        else:
            fields = ["donor1", "donor2a"]
            w = lab[fields].min(axis=1)
            yes = w.gt(1.96)
            warn = w.lt(-1.96)
            out["repeat_growth"] = lab.repurchase_increased_growth
        if not np.isfinite(lab[fields].to_numpy()).all():
            raise ValueError("Missing reading. Keep it unresolved before scoring")
        np.testing.assert_array_equal(yes, lab.outcome.eq("pass"))
        np.testing.assert_array_equal(warn, lab.flag)
        out[fields] = lab[fields]
        out["warning"] = np.where(warn, "yes", "no")
    out["hit"] = yes
    return out


def precision(ranks, positive, weights):
    """Average precision with integer multiplicities for entire chemical families."""
    idx = np.argsort(ranks)
    truth = positive[idx]
    if not truth.any():
        return np.full(len(weights), np.nan)
    w = weights[:, idx]
    pos = truth * w
    found = pos.sum(axis=1)
    # Tied copies of a resampled parent pass the threshold together.
    at = np.cumsum(pos, axis=1)[:, truth] / np.maximum(
        1, np.cumsum(w, axis=1)[:, truth]
    )
    return np.divide(
        (at * pos[:, truth]).sum(axis=1),
        found,
        out=np.full(len(w), np.nan),
        where=found > 0,
    )


def evaluate(folder, lab, scope):
    n = s.RUNS[scope]
    selected = json.loads((folder / (scope + "_picks.json")).read_text())
    rank = s.read(folder / "ranks.csv").set_index("key", verify_integrity=True)
    if set(rank.index) != set(lab.index):
        raise ValueError("Panel changed since registration")
    t = lab if scope == "screen" else lab[lab.peak_screen]
    y = t.hit.to_numpy(bool)
    k = rank.loc[t.index]
    w = np.vstack([np.ones(len(t), int), bootstrap(t.family)])
    control = precision(k.mean_rank.to_numpy(), y, w)
    methods = {v: m for m, v in s.METHODS.items()}
    pg = set(selected[s.METHODS["particles"]])
    simple = set(selected[s.METHODS["mean"]])
    rows = []
    for label, ids in selected.items():
        if len(set(ids)) != n or not set(ids) <= set(t.index):
            raise ValueError("Changed nominations")
        m = methods[label]
        order = k[m + "_rank"]
        if order.nsmallest(n).index.tolist() != ids:
            raise ValueError("Ranking changed")
        picks = t.loc[ids]
        ap = precision(order.to_numpy(), y, w)
        diff = ap - control
        lo, hi = interval(diff[1:])
        hits = int(picks.hit.sum())
        rows.append(
            {
                "phase": folder.name,
                "pool": scope,
                "method": label,
                "n": len(t),
                "families": t.family.nunique(),
                "available_hits": int(y.sum()),
                "hits": hits,
                "budget": n,
                "unknown": 0,
                "yield_min": hits / n,
                "yield_max": hits / n,
                "hit_families": picks.loc[picks.hit, "family"].nunique(),
                "shared_with_particles": len(pg & set(ids)),
                "shared_with_mean": len(simple & set(ids)),
                "warnings": int(picks.warning.eq("yes").sum()),
                "unknown_warnings": int(picks.warning.eq("unknown").sum()),
                "hits_with_peak": int((picks.hit & picks.peak_screen).sum()),
                "random_at_least": hypergeom.sf(hits - 1, len(t), int(y.sum()), n),
                "average_precision": ap[0],
                "gain_over_mean": diff[0],
                "lower": lo,
                "upper": hi,
                "draws_without_hit": int(np.isnan(ap[1:]).sum()),
            }
        )
    return pd.DataFrame(rows)


def run(check):
    for folder in (PHASE1, PHASE2):
        verify(folder)
    panel = s.rows()[1]
    lab = measurements(panel)
    results = pd.concat(
        [evaluate(f, lab, m) for f in [PHASE1, PHASE2] for m in s.RUNS],
        ignore_index=True,
    )
    for folder in [PHASE1, PHASE2]:
        r = s.read(folder / "ranks.csv").set_index("key", verify_integrity=True)
        lab = lab.join(r[["particles_rank", "mean_rank"]].add_prefix(folder.name + "_"))
    lab = lab.sort_values("predicted_particles_rank")
    methods = results.query("pool=='screen'")
    primary = methods[methods.phase.eq(PHASE1.name)].set_index("method")
    pg, mean, reverse = [
        primary.loc[s.METHODS[m]] for m in ("particles", "mean", "reverse")
    ]
    external = s.read(ROOT / "cohorts.csv")
    key = (
        external.primary
        & external.method.eq("ParticleGAN")
        & external.phase.eq("predicted")
        & external.pool.eq("screen")
    )
    if key.sum() != (2 if s.STUDY == "copd" else 1):
        raise ValueError("Missing external check")
    predictor = json.loads((ROOT / "agreement.json").read_text())
    gate = {
        "at_least_two_hit_families": bool(pg.hit_families >= 2),
        "beat_mean_and_reverse": bool(
            pg.hits > max(mean.hits + mean.unknown, reverse.hits + reverse.unknown)
        ),
        "positive_precision_lower": bool(pd.notna(pg.lower) and pg.lower > 0),
        "response_controls": predictor["predictor_cleared_controls"],
        "external_direction": bool(external.loc[key, "lower"].gt(0).all()),
        # A sufficient blood peak can only qualify a hit for tissue and harm review.
        "candidate_for_exposure_review": bool(pg.hits_with_peak > 0),
    }
    decision = {"checks": gate, "eligible_for_review": all(gate.values())}
    s.save(ROOT / "assay.csv", lab.reset_index(), check)
    s.save(ROOT / "methods.csv", results.round(9), check)
    s.save(ROOT / "decision.json", decision, check)
    print(
        methods[methods.method.isin(["ParticleGAN", "Observed mean"])][
            [
                "phase",
                "method",
                "hits",
                "budget",
                "shared_with_mean",
                "average_precision",
                "lower",
                "upper",
            ]
        ].to_string(index=False)
    )
    print(json.dumps(decision))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    run(ap.parse_args().check)
