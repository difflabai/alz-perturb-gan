"""Replay treatment studies, benefit–harm comparisons and subgroup forecasts in a temporary copy."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_formulation import verify

RESEARCH = Path(__file__).resolve().parent
# Each entry specifies the replay commands and the result files they must recreate.
STUDIES = {
    "confirmation_drift": (
        [["train.py", "freeze"], ["score.py"]],
        ["distributions.csv", "scores.csv", "summary.csv", "decision.csv"],
    ),
    "absolute_benefit": (
        [["forecast.py"], ["score.py"], ["utility.py"], ["missing.py"]],
        [
            "forecasts.csv",
            "scores.csv",
            "thresholds.csv",
            "clinical_effects.csv",
            "preferences.csv",
            "overlap.csv",
            "missing.csv",
        ],
    ),
    "activity_outcomes": (
        [
            ["train.py", "prepare"],
            ["train.py", "freeze"],
            ["analyze.py"],
            ["clinical.py"],
            ["variants.py"],
        ],
        [
            "forecasts.csv",
            "scores.csv",
            "paired_errors.csv",
            "priority_groups.csv",
            "selection.csv",
            "variants.csv",
            "clinical.csv",
            "wmh_comparison.csv",
        ],
    ),
    "recovery_targets": (
        [["evaluate.py"]],
        ["recovery.csv", "priority.csv", "priority_overlap.csv", "randomized.csv"],
    ),
    "ordinal_benefit": (
        [["forecast.py"], ["analyze.py"], ["secondary.py"]],
        [
            "forecasts.csv",
            "couplings.csv",
            "clinical.csv",
            "bounds.csv",
            "scores.csv",
            "comparisons.csv",
            "forecast_bounds.csv",
            "coarse_bounds.csv",
        ],
    ),
    "replicated_benefit": (
        [
            ["forecast.py"],
            ["score.py"],
            ["planning.py", "freeze"],
            ["planning.py", "score"],
        ],
        [
            "predictions.csv",
            "planning_curves.csv",
            "planning_scores.csv",
            "validation.csv",
            "performance.csv",
            "benchmark.csv",
            "evidence.csv",
            "replication.csv",
        ],
    ),
    "trial_completion": (
        [["analyze.py", "freeze"], ["analyze.py", "score"], ["prior_readout.py"]],
        [
            "forecasts.csv",
            "source_diagnostics.csv",
            "clinical.csv",
            "scores.csv",
            "comparisons.csv",
            "prior_margins.csv",
            "prior_scores.csv",
        ],
    ),
    "regimen_delivery": (
        [
            ["train.py", "prepare"],
            ["analyze.py", "freeze"],
            ["analyze.py", "score"],
            ["labels.py"],
        ],
        [
            "training/primary.csv",
            "training/secondary.csv",
            "priors.csv",
            "draws.csv",
            "clinical.csv",
            "curves.csv",
            "comparisons.csv",
            "label_checks.csv",
        ],
    ),
    "severe_outcomes": (
        [
            ["train.py", "prepare"],
            ["analyze.py", "freeze"],
            ["analyze.py", "update"],
            ["analyze.py", "score"],
            ["carrier.py", "update"],
            ["carrier.py", "score"],
        ],
        [
            "training/direct/active.csv",
            "training/direct/control.csv",
            "training/conditional/active.csv",
            "training/conditional/control.csv",
            "pooling.csv",
            "draws.csv",
            "fractions.csv",
            "source_only.csv",
            "updated.csv",
            "clinical.csv",
            "decomposition.csv",
            "scores.csv",
            "comparisons.csv",
            "carrier_updated.csv",
            "carrier_scores.csv",
        ],
    ),
    "event_enrichment": (
        [
            ["train.py", "prepare"],
            ["evaluate.py", "freeze"],
            ["evaluate.py", "anchor"],
            ["evaluate.py", "score"],
            ["genotype.py", "freeze"],
            ["genotype.py", "score"],
        ],
        [
            "training/natural/joint.csv",
            "training/natural/active.csv",
            "training/natural/control.csv",
            "training/enriched/joint.csv",
            "training/enriched/active.csv",
            "training/enriched/control.csv",
            "draws.csv",
            "source_fit.csv",
            "frozen.csv",
            "anchored.csv",
            "scores.csv",
            "comparisons.csv",
            "anchored_scores.csv",
            "clinical_effects.csv",
            "genotype_contrasts.csv",
            "standardized.csv",
        ],
    ),
    "calibrated_combination": (
        [
            ["calibrate.py"],
            ["validate.py", "freeze"],
            ["validate.py", "score"],
            ["function.py"],
        ],
        [
            "calibration.csv",
            "team/draws.csv",
            "team/source_checks.csv",
            "team/frozen.csv",
            "team/scores.csv",
            "team/matched.csv",
            "team/contrasts.csv",
            "adl_contrasts.csv",
            "dependence.csv",
        ],
    ),
    "combination": (
        [["forecast.py"], ["score.py"], ["thresholds.py"], ["followup.py"]],
        [
            "draws.csv",
            "frozen.csv",
            "scores.csv",
            "risks.csv",
            "contrasts.csv",
            "thresholds.csv",
            "decision.json",
            "loss_differences.csv",
            "followup.csv",
        ],
    ),
    "dose_retention": (
        [
            ["anchor.py", "prepare"],
            ["anchor.py", "freeze"],
            ["evaluate.py"],
            ["sensitivity.py"],
            ["external.py", "freeze"],
            ["external.py", "score"],
        ],
        [
            "additional_contrasts.csv",
            "loss_differences.csv",
            "ratio_limits.json",
            "external_frozen.csv",
            "external_scores.csv",
            "train-comparator.csv",
            "train-higher.csv",
            "draws.csv",
            "rates.csv",
            "frozen.csv",
            "contrasts.csv",
            "retention.json",
            "scores.csv",
            "decision.json",
        ],
    ),
    "everyday_function": (
        [["clinical.py"], ["score.py"]],
        [
            "arms.csv",
            "clinical.json",
            "scores.csv",
            "residuals.csv",
            "prediction_hashes.csv",
            "decision.json",
        ],
    ),
    "paired_response": (
        [["prepare.py"], ["forecast.py", "0"], ["forecast.py", "1"], ["score.py"]],
        [
            "development0.csv",
            "development1.csv",
            "observed.csv",
            "forecast0.csv",
            "forecast1.csv",
            "conditioning0.csv",
            "conditioning1.csv",
            "scores.csv",
            "decision.json",
        ],
    ),
    "arm_specific_response": (
        [
            ["forecast.py", "prepare"],
            ["forecast.py", "freeze", "0"],
            ["forecast.py", "freeze", "1"],
            ["score.py"],
            ["clinical_outcomes.py"],
        ],
        [
            "half0-comparator.csv",
            "half0-active.csv",
            "half1-comparator.csv",
            "half1-active.csv",
            "separate0.csv",
            "separate1.csv",
            "heldout.csv",
            "comparison.csv",
            "decision.json",
            "clinical.json",
        ],
    ),
    "clinical_response_replication": (
        [
            ["replicate.py", "prepare", "0"],
            ["replicate.py", "prepare", "1"],
            ["replicate.py", "freeze", "0"],
            ["replicate.py", "freeze", "1"],
            ["transfer.py", "predict", "0"],
            ["transfer.py", "predict", "1"],
            ["transfer.py", "score"],
            ["outcomes.py"],
            ["details.py"],
            ["variant_audit.py"],
        ],
        [
            "train0-comparator.csv",
            "train0-active.csv",
            "train1-comparator.csv",
            "train1-active.csv",
            "rates0.csv",
            "rates1.csv",
            "draws0.csv",
            "draws1.csv",
            "predictions0.csv",
            "predictions1.csv",
            "scores.csv",
            "decision.json",
            "effects.json",
            "details.json",
            "variant_audit.csv",
        ],
    ),
    "outcome_overlap": (
        [
            ["estimate.py", "margins", "0"],
            ["estimate.py", "margins", "1"],
            ["estimate.py", "forecast", "0"],
            ["estimate.py", "forecast", "1"],
            ["score.py"],
            ["treatment.py"],
        ],
        [
            "margins0.csv",
            "margins1.csv",
            "draws0.csv",
            "draws1.csv",
            "forecast0.csv",
            "forecast1.csv",
            "scores.csv",
            "comparison.csv",
            "decision.json",
            "treatment.json",
        ],
    ),
    "patient_outcomes": (
        [["reproduce.py"]],
        ["forecasts.csv", "reserved_predictions.csv", "scores.json"],
    ),
    "clinical_surrogates": (
        [["study.py", "freeze"], ["score.py"]],
        [
            "development.csv",
            "source_validation.csv",
            "frozen.csv",
            "scored.csv",
            "comparison.csv",
        ],
    ),
    "prevention_offers": (
        [["forecast.py", "freeze"], ["score.py"]],
        ["development.csv", "frozen.csv", "clinical.csv", "comparison.csv"],
    ),
    "external_program": (
        [["freeze.py"], ["score.py"]],
        ["checkpoint_receipts.csv", "frozen.csv", "scored.csv", "comparison.csv"],
    ),
    "functional_followup": (
        [["evaluate.py"], ["clinical.py"]],
        [
            "forecast_receipts.csv",
            "missing_score_bounds.csv",
            "fold_scores.csv",
            "review_folds.csv",
            "overall.csv",
            "decision.json",
            "arm_outcomes.csv",
            "clinical_differences.csv",
            "clinical.json",
            "transitions.csv",
        ],
    ),
    "head_to_head": (
        [
            ["source.py"],
            ["compare.py", "freeze"],
            ["clinical.py"],
            ["compare.py", "score"],
        ],
        [
            "development.csv",
            "source_cv.csv",
            "seed_effects.csv",
            "source_effects.csv",
            "frozen.csv",
            "model_selection.json",
            "direct.csv",
            "clinical.json",
            "scores.csv",
            "comparison.csv",
            "decision.json",
        ],
    ),
    "functional_transfer": (
        [["reproduce.py"]],
        ["forecasts.csv", "scored_forecasts.csv", "scores.json"],
    ),
    "trial_replication": (
        [["reproduce.py"]],
        ["forecasts.csv", "scored_trials.csv", "clinical_effects.csv", "scores.json"],
    ),
    "participant_outcomes": ([["check.py"], ["reproduce.py"]], ["scores.json"]),
    "dose_window": (
        [
            ["next_dose.py", "--self-test"],
            ["prepare.py"],
            ["model.py", "freeze"],
            ["score.py"],
            ["cases.py"],
            ["clinical.py"],
            ["plot.py"],
        ],
        [
            "development.csv",
            "reserved_inputs.csv",
            "reserved_outcomes.csv",
            "split.csv",
            "forecasts.csv",
            "scored.csv",
            "onsets.csv",
            "assay_cost.csv",
            "comparison.csv",
            "verification.csv",
            "decision.json",
            "case_curves.csv",
            "case_sensitivity.csv",
            "clinical.json",
            "case_curves.png",
        ],
    ),
    "molecular_counterscreen": (
        [["model.py", "freeze"], ["score.py"]],
        ["forecasts.csv", "scored.csv", "comparison.csv", "decision.json", "panel.csv"],
    ),
    "medication_reduction": (
        [["forecast.py", "freeze"], ["score.py"], ["clinical.py"], ["additional.py"]],
        [
            "priors.csv",
            "seed_risks.csv",
            "validation.csv",
            "updating.csv",
            "decision.json",
            "clinical.csv",
            "margins.csv",
            "secondary.csv",
        ],
    ),
    "falls": (
        [["prepare.py"], ["model.py", "freeze"], ["bands.py"], ["score.py"]],
        [
            "selection.csv",
            "development.csv",
            "reserved_inputs.csv",
            "calibration.csv",
            "community_test.csv",
            "forecasts.csv",
            "bands.csv",
            "scored.csv",
            "comparison.csv",
            "observed.csv",
            "decision.json",
        ],
    ),
    "treatment_setting": (
        [["freeze.py"], ["score.py"], ["clinical.py"]],
        [
            "forecasts.csv",
            "checkpoints.csv",
            "scored.csv",
            "shifts.csv",
            "clinical.csv",
        ],
    ),
    "telmisartan": (
        [["model.py", "freeze"], ["score.py"], ["sensitivity.py"], ["cognition.py"]],
        [
            "development.csv",
            "reserved_inputs.csv",
            "forecasts.csv",
            "scored.csv",
            "comparison.csv",
            "clinical.csv",
            "availability.csv",
            "sensitivity.csv",
            "cognition.csv",
        ],
    ),
    "assay_exposure": (
        [["calibrate.py"], ["exposure.py"]],
        ["radii.csv", "decisions.csv", "validation.csv", "case.json"],
    ),
    "candidate_translation": ([["audit.py"]], ["audit.json"]),
    "treatment_withdrawal": (
        [["models.py"], ["compare.py", "freeze"], ["compare.py", "score"]],
        ["locked.json", "scored.csv", "mean_errors.csv"],
    ),
    "subgroup_transfer": ([["score.py"]], ["predictions.csv", "errors.csv"]),
    "arm_transport": (
        [
            ["split_arms.py"],
            ["score.py", "freeze"],
            ["score.py", "score"],
            ["clinical.py"],
        ],
        [
            "active.csv",
            "control.csv",
            "seed_forecasts.csv",
            "forecasts.csv",
            "external_scores.csv",
            "comparisons.csv",
            "decision.json",
            "clinical_effects.csv",
        ],
    ),
    "local_risk": (
        [["calibrate.py", "freeze"], ["calibrate.py", "score"], ["clinical.py"]],
        [
            "forecasts.csv",
            "empirical_intervals.csv",
            "external_scores.csv",
            "paired_brier.csv",
            "observed_effects.csv",
            "decision.json",
            "clinical_bounds.csv",
        ],
    ),
    "treatment_timing": (
        [["forecast.py", "freeze"], ["forecast.py", "score"], ["clinical.py"]],
        [
            "seed_risks.csv",
            "frozen.csv",
            "metrics.csv",
            "comparisons.csv",
            "effects.csv",
            "decision.json",
            "clinical.json",
        ],
    ),
    "event_readout": (
        [
            ["readout.py", "freeze"],
            ["readout.py", "score"],
            ["resample.py"],
            ["bounds.py"],
        ],
        [
            "cutoffs.csv",
            "source_risks.csv",
            "forecasts.csv",
            "scores.csv",
            "paired.csv",
            "decision.json",
            "resamples.csv",
            "event_bounds.csv",
            "reported_bounds.csv",
        ],
    ),
    "clinical_decision_transfer": (
        [
            ["policy.py", "freeze"],
            ["policy.py", "score"],
            ["clinical.py"],
            ["readout.py"],
        ],
        [
            "source_estimates.csv",
            "frozen_rules.csv",
            "policy_values.csv",
            "direct_effects.csv",
            "clinical_details.json",
            "effect_transfer.csv",
            "uniform_comparisons.csv",
            "readout.csv",
        ],
    ),
    "benefit_harm_transfer": (
        [
            ["pair_trials.py"],
            ["compare.py", "freeze"],
            ["compare.py", "score"],
            ["clinical.py"],
        ],
        [
            "history.csv",
            "historical_errors.csv",
            "locked.json",
            "scores.csv",
            "effects.json",
            "clinical_results.json",
        ],
    ),
    "treatment_policy": (
        [
            ["split_trial.py"],
            ["evaluate.py", "freeze"],
            ["evaluate.py", "score"],
            ["secondary.py"],
            ["decision.py"],
        ],
        [
            "development0.csv",
            "development1.csv",
            "frozen_rules.csv",
            "evaluation_counts.csv",
            "policy_values.csv",
            "secondary_counts.csv",
            "secondary_values.csv",
            "decision.json",
        ],
    ),
    "functional_response": (
        [["audit.py"], ["outcomes.py"], ["compare.py"]],
        ["outcomes.json", "rules.csv", "scores.csv"],
    ),
    "treatment_decisions": ([["effects.py"]], ["effects.csv"]),
    "assay_clearance": (
        [
            ["prefix.py", "partition"],
            ["prefix.py", "freeze"],
            ["score.py"],
            ["test_prefix.py"],
            ["figures.py"],
            ["transfer.py", "freeze"],
            ["transfer.py", "score"],
        ],
        [
            "calibration_0.csv",
            "calibration_1.csv",
            "calibration_2.csv",
            "margins.csv",
            "prefixes.csv",
            "evaluated.csv",
            "performance.csv",
            "functional_measurements.csv",
            "external_margins.csv",
            "external_forecasts.csv",
            "external_prefixes.csv",
            "external_evaluated.csv",
            "external_performance.csv",
        ],
    ),
    "assay_confirmation": (
        [
            ["prepare.py"],
            ["model.py", "freeze"],
            ["score.py"],
            ["sensitivity.py"],
            ["evidence.py"],
        ],
        [
            "development.csv",
            "reserved_inputs.csv",
            "reserved_outcomes.csv",
            "split.csv",
            "forecasts.csv",
            "scored.csv",
            "performance.csv",
            "paired_errors.csv",
            "retest_picks.csv",
            "sensitivity_forecasts.csv",
            "sensitivity.csv",
            "functional_context.csv",
        ],
    ),
    "home_program": (
        [["freeze.py"], ["evaluate.py"], ["clinical.py"], ["placement.py"]],
        [
            "forecasts.csv",
            "scores.csv",
            "results.csv",
            "sensitivity.json",
            "placement_results.csv",
        ],
    ),
    "nutrition_outcomes": (
        [
            ["analyze.py", "freeze"],
            ["analyze.py", "score"],
            ["diagnostics.py"],
            ["arm_models.py", "freeze"],
            ["arm_comparison.py"],
            ["setting_effects.py"],
        ],
        [
            "seed_risks.csv",
            "frozen.csv",
            "metrics.csv",
            "comparisons.csv",
            "effects.csv",
            "decision.json",
            "weighted_scores.csv",
            "arm_diagnostics.csv",
            "arm_seed_risks.csv",
            "arm_forecasts.csv",
            "arm_metrics.csv",
            "arm_comparisons.csv",
            "arm_weighted_scores.csv",
            "arm_decision.json",
            "setting_effects.csv",
        ],
    ),
    "symptom_relief": (
        [["analyze.py", "freeze"], ["analyze.py", "score"], ["counts.py"]],
        [
            "index.csv",
            "forecasts.csv",
            "scores.csv",
            "results.csv",
            "thresholds.csv",
            "count_results.csv",
        ],
    ),
    "functional_transport": (
        [
            ["prepare.py", "inputs"],
            ["forecast.py"],
            ["prepare.py", "outcomes"],
            ["score.py"],
            ["variants.py"],
            ["anchor.py", "freeze"],
            ["anchor.py", "score"],
        ],
        [
            "development.csv",
            "target_inputs.csv",
            "forecasts.csv",
            "target_outcomes.csv",
            "arms.csv",
            "metrics.csv",
            "decision.json",
            "allocation.csv",
            "paired_errors.csv",
            "coverage.json",
            "secondary.csv",
            "anchor_forecasts.csv",
            "anchor_scores.csv",
            "workload.csv",
            "support.csv",
        ],
    ),
    "historical_controls": (
        [["train.py", "replay"], ["evaluate.py"], ["daily_function.py"]],
        ["source_summary.csv", "curves.csv", "feasibility.csv", "forecast_bounds.csv", "target_comparisons.csv", "adept_outcomes.csv"],
    ),
    "active_rehabilitation": (
        [["response.py"]], ["support.csv", "randomized_response.csv", "adjustment.csv"],
    ),
    "conditioned_benefit": (
        [["evaluate.py"], ["routing.py"], ["interactions.py"], ["external.py"]],
        ["support.csv", "contrasts.csv", "scores.csv", "policies.csv", "decision.json",
         "route_probe.csv", "paired_fits.csv", "interactions.csv", "functional_events.csv",
         "external_target.csv", "external_forecasts.csv", "source_cutoffs.csv"],
    ),
    "baseline_prognosis": (
        [["clinical.py"], ["patient_events.py"], ["evaluate.py"], ["compare_fits.py"]],
        [
            "fit_comparison.csv",
            "arms.csv",
            "effects.csv",
            "overlap.csv",
            "secondary.csv",
            "events.csv",
            "attrition.csv",
            "scores.csv",
            "residuals.csv",
            "decision.json",
        ],
    ),
    "program_transfer": (
        [["project.py"], ["evaluate.py"], ["clinical.py"]],
        [
            "calibration.csv",
            "weights.csv",
            "forecasts.csv",
            "errors.csv",
            "scores.csv",
            "decision.json",
            "paired.csv",
            "transport.csv",
            "clinical.csv",
        ],
    ),
    "withdrawal_margins": (
        [["project.py"], ["evaluate.py"], ["clinical.py"], ["sensitivity.py"]],
        ["forecasts.csv", "borrowing.csv", "operating.csv", "errors.csv", "decision.json",
         "absolute.csv", "clinical_margins.csv", "sensitivity.csv"],
    ),
    "followup_screen": (
        [["project.py", "inputs"], ["train.py", "freeze"], ["project.py", "outcomes"], ["evaluate.py"], ["clinical.py"]],
        ["forecast_hashes.csv", "policies.csv", "arm_counts.csv", "scores.csv", "decision.json", "transitions.csv", "clinical_screens.csv"],
    ),
    "baseline_risk_transfer": (
        [["forecast.py"], ["without_local.py"], ["evaluate.py"], ["quadrature.py"]],
        ["forecasts.csv", "count_probabilities.csv", "support.json", "source_only_counts.csv",
         "scores.csv", "decision.json", "clinical.csv", "thresholds.csv", "quadrature.csv"],
    ),
    "prognostic_adjustment": (
        [["project.py"], ["train.py", "freeze"], ["evaluate.py"], ["clinical.py"], ["linked.py"]],
        ["forecast_hashes.csv", "flow.csv", "contrasts.csv", "planning.csv", "folds.csv",
         "prediction_error.csv", "decision.json", "clinical.csv", "reference_planning.csv",
         "responder_contrasts.csv"],
    ),
    "replication_intervals": (
        [["forecast.py"], ["evaluate.py"], ["sensitivity.py"]],
        ["calibration.csv", "forecasts.csv", "clinical.csv", "scores.csv",
         "external_checks.csv", "external_summary.csv", "decisions.csv", "sensitivity.csv"],
    ),
    "symptom_assessment": (
        [["prepare.py"], ["train.py", "freeze"], ["score.py"], ["clinical.py"]],
        ["forecast_hashes.csv", "scores.csv", "arms.csv", "linked.csv"],
    ),
    "forecast_support": (
        [["forecast.py"], ["score.py"], ["absolute.py"]],
        ["forecasts.csv", "scores.csv", "coverage.csv", "clinical.csv", "absolute.csv"],
    ),
    "vitamin_d_transfer": (
        [["forecast.py"], ["score.py"], ["rates.py"], ["clinical_contrast.py"]],
        [
            "forecasts.csv",
            "holdout.csv",
            "supplement_scores.csv",
            "compatibility.csv",
            "precision.csv",
            "decision.csv",
            "absolute_rates.csv",
            "clinical_contrast.csv",
        ],
    ),
    "meaningful_change": (
        [["forecast.py"], ["score.py"]],
        [
            "forecasts.csv",
            "scores.csv",
            "comparisons.csv",
            "arms.csv",
            "contrasts.csv",
            "collateral.csv",
        ],
    ),
    "event_free_time": (
        [
            ["model.py", "prepare"],
            ["model.py", "replay", "primary", "22"],
            ["model.py", "replay", "primary", "251"],
            ["model.py", "replay", "challenger", "22"],
            ["model.py", "replay", "challenger", "251"],
            ["forecast.py"],
            ["score.py"],
        ],
        [
            "development.csv",
            "forecasts.csv",
            "metrics.csv",
            "areas.csv",
            "decision.json",
        ],
    ),
    "statin_repurposing": (
        [("forecast.py",), ("score.py",), ("figure_sensitivity.py",)],
        ["calibration.csv", "forecasts.csv", "contrasts.csv", "scores.csv", "decision.json", "event_differences.csv", "figure_sensitivity.csv"],
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_inputs(workspace):
    for study in STUDIES:
        shutil.copytree(
            RESEARCH / study,
            workspace / "research" / study,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".inputs"),
        )
    panel = json.loads((RESEARCH / "candidate_translation/panel.json").read_text())
    for relative in [panel["catalog"], "paper_watch/alztest/harness.py"]:
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RESEARCH.parent / relative, target)


def main():
    print(f"Verified formulation for {verify()} treatment checkpoints", flush=True)
    # Single-threaded BLAS matches the environment used to freeze the numeric outputs.
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    with tempfile.TemporaryDirectory(prefix="difflab-treatment-replay-") as folder:
        workspace = Path(folder)
        copy_inputs(workspace)
        for study, (commands, outputs) in STUDIES.items():
            path = workspace / "research" / study
            for output in outputs:
                (path / output).unlink()
            for script, *args in commands:
                subprocess.run(
                    [sys.executable, "-B", str(path / script), *args],
                    cwd=workspace,
                    env=env,
                    check=True,
                )
            for output in outputs:
                if digest(path / output) != digest(RESEARCH / study / output):
                    raise ValueError(
                        f"replay differs from the recorded result in {study}/{output}"
                    )
            print(f"Verified {study} ({len(outputs)} result files)", flush=True)


if __name__ == "__main__":
    main()
