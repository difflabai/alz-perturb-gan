"""Compare equal SD calibration on both sides of the completed EMPF confirmation.

Run with the research interpreter and --runs /path/to/retained/runs. Only
development caches are read. The output is a post-hoc comparison on the
original 17 fit/seed pairs, including the shared empirical streams on folds 3–8.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path[:0] = [str(ANALYSIS / "improve_20261109/r5"), str(ANALYSIS / "coverage_empf_20261117")]
import architecture_score as arch
import baselines
import calibration
import interval_metrics
import run as pilot
import score as confirmation

GROUPS = ("sd", "combined")
METRICS = ("interval_score", "coverage", "width")


def regenerate(cache, fold, seed):
    real = arch.E.load_real(cache)

    # The confirmation uses the covariance-challenge replicate for folds 0–2
    # and the original fixed stage-blind empirical stream on the later folds.
    stream = nullcontext()
    if fold < 3:
        def covariance_rng(real_fold, index):
            key = arch.E.MX.stable_seed("covariance-challenge", 20261114, real_fold.panel,
                                       real_fold.fold, real_fold.donors[index], seed)
            return np.random.default_rng(key)
        stream = patch.object(baselines, "_target_rng", covariance_rng)
    with stream:
        bags, _ = baselines.generate("resample_blind", real, M=32, K=256, kpc=64)
    sample = arch.E.MX.pc_bag_summary(bags["pcs"].astype(np.float32))
    low, high = interval_metrics.bounds(sample, "percentile")
    held = real.is_heldout
    return (low[held], high[held], arch.observed_summaries(real, 64)[:, held],
            real.donors[held], real.donors[~held])


def score_pair(low, high, observed, donors, train):
    if len(set(donors)) != len(donors) or set(donors) & set(train):
        raise ValueError("Expected unique held-out donors disjoint from all training donors")
    held = np.ones(len(donors), dtype=bool)
    halves = confirmation.split_halves(donors, held, arch.E.MX.stable_seed)
    lo, hi = low.copy(), high.copy()
    for cal, test in (halves, halves[::-1]):
        record = calibration.fit_sd(low[cal], high[cal], observed[0, cal], donors[cal], train)
        lo[test], hi[test] = calibration.apply_sd(low[test], high[test], record, donors[test])
    per_donor = {}
    for i, donor in enumerate(donors):
        scores = pilot.scores(lo, hi, observed, np.arange(len(donors)) == i, interval_metrics)
        per_donor[str(donor)] = {group: scores[group]["interval_score"] for group in GROUPS}
    return (pilot.scores(low, high, observed, held, interval_metrics),
            pilot.scores(lo, hi, observed, held, interval_metrics), per_donor)


def empirical_intervals(runs, fit, bounds_dir):
    fold, seed = fit["fold"], fit["seed"]
    ref_path = runs / Path(fit["reference"]).relative_to("runs")
    if arch.E.sha256(ref_path) != fit["reference_sha256"]:
        raise ValueError(f"Changed empirical score for fold {fold}, seed {seed}")
    original = json.loads(ref_path.read_text())
    cache = runs / f"improve_20261109/caches/hvg2000/fold{fold}"
    cache_sha = arch.E.sha256(cache / "manifest.json")
    if cache_sha != original["fingerprint"]["cache_sha256"]:
        raise ValueError(f"Changed cache for fold {fold}")
    if bounds_dir is None:
        low, high, observed, donors, train = regenerate(cache, fold, seed)
    else:
        with np.load(bounds_dir / (fit["reference_sha256"] + ".npz"), allow_pickle=False) as data:
            if str(data["cache_manifest_sha256"].item()) != cache_sha:
                raise ValueError(f"Cached bounds from different fold than {ref_path}")
            low, high, observed, donors, train = (
                data[key] for key in ("low", "high", "observed", "donors", "train_donors"))
    manifest = json.loads((cache / "manifest.json").read_text())
    if (set(train) != set(manifest["train_donors"]) or
            set(donors) != set(manifest["heldout_donors"]) or
            observed.shape != (arch.E.DEFAULT_PC_REPEATS, len(donors), 100)):
        raise ValueError(f"Incorrect donor identities or bag dimensions for {ref_path}")
    raw, calibrated, per_donor = score_pair(low, high, observed, donors, train)
    expected = original["intervals"]["heldout"]["percentile"]
    error = max(abs(value - expected[group][metric])
                for group, values in raw.items() for metric, value in values.items())
    if not all(np.isfinite(value) for group in raw.values() for value in group.values()) or error > 1e-8:
        raise ValueError(f"Empirical raw intervals failed reproduction on {ref_path}: {error:g}")
    return {"max_raw_error": error, **{f"{group}_{metric}": calibrated[group][metric]
                                       for group in GROUPS for metric in METRICS}}, per_donor


def donor_sensitivity(pairs):
    """Weight each unique donor equally after averaging its repeated evaluations."""
    result = {}
    for group in GROUPS:
        result[group] = {}
        for baseline in ("empirical", "B"):
            delta = np.array([np.mean([row[baseline][group] - row["A"][group] for row in visits])
                              for visits in pairs.values()])
            leave_one_out = (delta.sum() - delta) / (len(delta) - 1)
            result[group][f"{baseline}_minus_A"] = {
                "mean_difference": float(delta.mean()), "n_donors_A_lower": int((delta > 0).sum()),
                "n_donors": len(delta),
                "delete_one_min": float(leave_one_out.min()), "delete_one_max": float(leave_one_out.max()),
            }
    return result


def compare(runs, bounds_dir):
    record = json.loads((HERE / "completion/analysis.json").read_text())
    if record["status"] != "COMPLETE":
        raise ValueError("Matched comparison requires a COMPLETE confirmation analysis")
    fits = record["secondary"]["empirical_stage_blind"]["fits"]
    expected = set(confirmation.CONFIRMATION)
    if len(fits) != len(expected) or {(f["fold"], f["seed"]) for f in fits} != expected:
        raise ValueError("Expected all 17 non-pilot confirmation fits")
    scoring_digest = confirmation.scoring_digest(json.loads(confirmation.PIN.read_text()))
    by_reference = {}
    rows = {}
    donor_pairs = defaultdict(list)
    for fit in fits:
        fold, seed = fit["fold"], fit["seed"]
        key = f"fold{fold}/seed{seed}"
        score_path = runs / "coverage_empf_confirm_20261120/scores" / key / "score.json"
        score = json.loads(score_path.read_text())
        if score.get("status") != "scored" or score.get("confirmation_fit") is not True:
            raise ValueError(f"{key} requires a completed non-pilot score")
        if (score.get("fold"), score.get("seed")) != (fold, seed):
            raise ValueError(f"Score belongs to a different fold or seed: {score_path}")
        if score["hashes"]["experiment_manifest_sha256"] != scoring_digest:
            raise ValueError(f"Score for {key} differs from the frozen scoring sources")
        digest = fit["reference_sha256"]
        if digest not in by_reference:
            print(f"Scoring {fit['reference']}", file=sys.stderr, flush=True)
            by_reference[digest] = empirical_intervals(runs, fit, bounds_dir)
        calibrated = record["per_fit"][key]["calibrated"]
        empirical, by_donor = by_reference[digest]
        fit_rows = score["rows"]
        if any(set(fit_rows[arm]["per_donor_heldout"]) != set(by_donor) for arm in ("A", "B")):
            raise ValueError(f"Empirical and model donor identities differ on {key}")
        model_scores = {}
        for arm in ("A", "B"):
            model_scores[arm] = {}
            for donor in by_donor:
                cell = fit_rows[arm]["per_donor_heldout"][donor]["calibrated"]
                model_scores[arm][donor] = {group: cell[group]["interval_score"] for group in GROUPS}
            for group in GROUPS:
                mean = np.mean([point[group] for point in model_scores[arm].values()])
                expected_score = calibrated[arm][f"{group}_interval_score"]
                if not np.isclose(mean, expected_score, atol=1e-12, rtol=0):
                    raise ValueError(f"Per-donor scores do not reproduce {key}/{arm}/{group}")
        for donor, scores in by_donor.items():
            donor_pairs[donor].append({"empirical": scores, "A": model_scores["A"][donor],
                                       "B": model_scores["B"][donor]})
        rows[key] = {"empirical_score_sha256": digest, "empirical": empirical,
                     "A": calibrated["A"], "B": calibrated["B"]}
    summary = {}
    for group in GROUPS:
        for metric in METRICS:
            key = f"{group}_{metric}"
            summary[key] = {arm: float(np.mean([r[arm][key] for r in rows.values()]))
                            for arm in ("empirical", "A", "B")}
            if metric == "interval_score":
                summary[key]["n_A_lower_than_empirical"] = sum(
                    r["A"][key] < r["empirical"][key] for r in rows.values())
                summary[key]["n_B_lower_than_empirical"] = sum(
                    r["B"][key] < r["empirical"][key] for r in rows.values())
    return {"confirmation_sha256": arch.E.sha256(HERE / "completion/analysis.json"),
            "comparison": "post-hoc matched cross-fitted SD calibration on development donors",
            "n_fit_pairs": len(rows), "n_distinct_empirical_streams": len(by_reference),
            "summary": summary, "donor_sensitivity": donor_sensitivity(donor_pairs), "pairs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bounds-dir", type=Path, help="reuse donor-aligned raw empirical bounds")
    args = parser.parse_args()
    result = compare(args.runs.resolve(), args.bounds_dir)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
