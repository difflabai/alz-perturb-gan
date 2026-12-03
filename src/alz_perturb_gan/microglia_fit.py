"""Fit lifecycle and read-only verification shared by the microglia CLI and runtime.

A trainer holds fit.lock across training, reconciliation and audit. It records each
transition after the files that support it. Readers verify the recorded audit
and its checkpoint receipts without creating files in the fit directory.
"""

import enum
import hashlib
import json
from pathlib import Path

from . import durable_state as ds

AUDIT_FILES = ("config.json", "fit_receipt.json", "no_skip_audit.json")
FIT_STATE = "fit_state.json"
FIT_LOCK = "fit"  # FileLock(<fit>/fit) locks <fit>/fit.lock
AUDIT_PASSED = "passed_actual_full_EMPF_no_skips"
# Older native generation updated a training receipt's status to "completed".
TRAINER_RECEIPT_STATUSES = ("training_completed", "completed")


class Fit(enum.Enum):
    ABSENT = "absent"
    CONFIGURED = "configured"
    TRAINING = "training"
    FAILED_RESUMABLE = "failed_resumable"
    TRAINED = "trained"  # final.pt, no fit_receipt.json
    RECEIPTED = "receipted"  # final.pt + fit_receipt.json
    AUDITED = "audited"  # no_skip_audit.json passed after check_fit
    STRANDED = "stranded"  # epoch mismatch; left by --adopt-epoch, or --audit-under-epoch from its own epoch
    DAMAGED = "damaged"  # the files no longer support the recorded state; left only by --repair


EPOCH_CHECKED = (
    Fit.ABSENT,
    Fit.CONFIGURED,
    Fit.TRAINING,
    Fit.FAILED_RESUMABLE,
    Fit.TRAINED,
    Fit.RECEIPTED,
)
# DAMAGED -repair_to_<state>-> the state the files support (infer_fit without check_fit: at most RECEIPTED).
_REPAIR_TARGETS = (
    Fit.ABSENT,
    Fit.CONFIGURED,
    Fit.FAILED_RESUMABLE,
    Fit.TRAINED,
    Fit.RECEIPTED,
    Fit.AUDITED,
)
FIT_TRANSITIONS = {
    (Fit.ABSENT, "configure"): Fit.CONFIGURED,
    (Fit.CONFIGURED, "start"): Fit.TRAINING,
    (Fit.TRAINING, "checkpoint"): Fit.TRAINING,
    (Fit.TRAINING, "error"): Fit.FAILED_RESUMABLE,
    (Fit.FAILED_RESUMABLE, "resume"): Fit.TRAINING,
    (Fit.TRAINING, "final_written"): Fit.TRAINED,
    # An error can be journaled after final.pt landed.
    (Fit.FAILED_RESUMABLE, "final_written"): Fit.TRAINED,
    (Fit.TRAINED, "receipt_written"): Fit.RECEIPTED,
    (Fit.TRAINED, "reconstruct_receipt"): Fit.RECEIPTED,
    (Fit.RECEIPTED, "audit_passed"): Fit.AUDITED,
    (Fit.RECEIPTED, "audit_failed"): Fit.RECEIPTED,
    **{(state, "epoch_mismatch"): Fit.STRANDED for state in EPOCH_CHECKED},
    # pre-#19 fits without train_start.json: resume or audit only after an explicit --adopt-epoch
    (Fit.FAILED_RESUMABLE, "adopt_epoch"): Fit.FAILED_RESUMABLE,
    (Fit.TRAINED, "adopt_epoch"): Fit.TRAINED,
    (Fit.RECEIPTED, "adopt_epoch"): Fit.RECEIPTED,
    (Fit.STRANDED, "adopt_epoch"): Fit.FAILED_RESUMABLE,
    (Fit.STRANDED, "adopt_epoch_trained"): Fit.TRAINED,
    # guard: the live manifest digest of the running checkout is the fit's own (stranded) epoch
    (Fit.STRANDED, "audit_under_epoch"): Fit.AUDITED,
    # A recorded state the files no longer support (a deleted final.pt, receipt or audit) is journaled as
    # DAMAGED; only an explicit --repair moves it back to the state the files support.
    **{
        (state, "damaged"): Fit.DAMAGED
        for state in (
            Fit.ABSENT,
            Fit.CONFIGURED,
            Fit.TRAINED,
            Fit.RECEIPTED,
            Fit.AUDITED,
        )
    },
    **{(Fit.DAMAGED, "repair_to_" + state.value): state for state in _REPAIR_TARGETS},
}
# No terminal state: AUDITED leaves only through 'damaged', which train records when its files fail to verify.
FIT_MACHINE = ds.Machine(
    "microglia_fit",
    Fit,
    Fit.ABSENT,
    (),
    FIT_TRANSITIONS,
    adopt_entries=(
        Fit.CONFIGURED,
        Fit.FAILED_RESUMABLE,
        Fit.TRAINED,
        Fit.RECEIPTED,
        Fit.AUDITED,
    ),
)


def read_record(path):
    """A JSON object, or None when no record exists."""
    try:
        record = json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return None
    if not isinstance(record, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return record


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audited_digest(fit):
    audit = read_record(Path(fit) / "no_skip_audit.json")
    return None if audit is None else audit.get("application_source_manifest_sha256")


def audited_metadata(fit):
    """The receipt pins every snapshot; the audit binds the final checkpoint to its training record."""
    return {name: sha(Path(fit) / name) for name in AUDIT_FILES}


def _recorded_object(record, key):
    value = record.get(key, {})
    if not isinstance(value, dict):
        raise ds.CorruptState(f"{FIT_STATE}: {key} must be an object. Inspect it, then run train --readopt")
    return value


def recorded_metadata(snap):
    """Only a missing pin set represents an older fit. A malformed set cannot verify one."""
    evidence = _recorded_object(_recorded_object(snap.data, "adopted"), "evidence")
    for record in (snap.data, evidence):
        if "audited_metadata" in record:
            pins = _recorded_object(record, "audited_metadata")
            if not all(isinstance(pins.get(name), str) and len(pins[name]) == 64 for name in AUDIT_FILES):
                raise ds.CorruptState(f"{FIT_STATE}: invalid audit hashes. Inspect it, then run train --readopt")
            return pins
    return None


def check_recorded_metadata(fit, snap):
    pins = recorded_metadata(snap)
    if pins:
        for name, current in audited_metadata(fit).items():
            if current != pins[name]:
                raise ValueError(f"{name} differs from the recorded audit")
    elif "audit_sha256" in snap.data:
        # Fit states written before the three metadata hashes were recorded.
        if sha(Path(fit) / "no_skip_audit.json") != snap.data["audit_sha256"]:
            raise ValueError("no_skip_audit.json differs from the recorded audit")
    else:
        evidence = snap.data.get("adopted", {}).get("evidence", {})
        if (
            "audit_source_manifest_sha256" in evidence
            and audited_digest(fit) != evidence["audit_source_manifest_sha256"]
        ):
            raise ValueError("no_skip_audit.json differs from the adopted source manifest")


def check_weights(fit, receipt):
    snapshots = receipt.get("snapshots_SHA256")
    if not isinstance(snapshots, dict):
        raise ValueError("fit receipt is missing its snapshot hashes")
    if set(snapshots) != {"5000", "10000", "15000", "16000", "17000", "18000", "19000"}:
        raise ValueError("fit does not retain the full declared snapshot set")
    expected = {"final.pt": receipt["final_SHA256"]}
    expected.update({f"snap_{step}.pt": digest for step, digest in snapshots.items()})
    for name, digest in expected.items():
        if sha(fit / name) != digest:
            raise ValueError(f"checkpoint hash mismatch: {name}")
    return expected


def read_fit_state(fit):
    """Read and validate a fit snapshot and its journal without taking a write lock."""
    state = ds.StateFile(Path(fit) / FIT_STATE, FIT_MACHINE, recover=False)
    try:
        snap = state.read_checked()
        if snap is not None and snap.state is Fit.AUDITED:
            recorded_metadata(snap)
        return snap
    except ds.CorruptState as exc:
        raise ValueError(f"{fit}: unreadable fit state ({exc}). Use microglia_runtime train --readopt") from exc


def require_audited(fit):
    """An explicit fit must be AUDITED. Legacy fits rely on their on-disk audit."""
    snap = read_fit_state(fit)
    if snap is None:
        return
    if snap.state is not Fit.AUDITED:
        raise ValueError(
            f"{Path(fit) / FIT_STATE} records {snap.state.name}; only an AUDITED fit generates "
            "(microglia_runtime train reconciles, audits or reports it)"
        )
    check_recorded_metadata(fit, snap)


def check_selected_fit(fit, selected_fit, model_path, weights):
    """The retained pilot also pins its training trace and historical audit."""
    fit = Path(fit).resolve()
    if fit != Path(selected_fit).resolve():
        return
    selected = json.loads(Path(model_path).read_bytes())
    if read_record(fit / "no_skip_audit.json") != selected["no_skip_audit"]:
        raise ValueError("selected model audit differs from the completed native EMPF pilot")
    if weights != selected["weights_sha256"]:
        raise ValueError("selected model weights differ from the completed native EMPF pilot")
    for name, digest in selected["metadata_sha256"].items():
        if sha(fit / name) != digest:
            raise ValueError(f"selected model metadata changed: {name}")
