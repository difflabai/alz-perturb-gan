"""State recorded beside a generated NPZ and its receipt.

The public CLI and scorers inspect this model without writing. The runtime
holds the output lock while applying transitions and publishing the pair.
"""
import enum
import hashlib
import json
from pathlib import Path

from . import durable_state as ds


class Out(enum.Enum):
    NONE = "none"                        # neither file exists
    STAGING = "staging"                  # generating under run-specific pending names
    STAGED = "staged"                    # both pending files passed their post-checks
    PROMOTING = "promoting"              # replacements may have started, recover forward
    COMMITTED = "committed"              # the NPZ and receipt match the recorded hashes
    INCONSISTENT = "inconsistent"        # mismatched, foreign or lost pair
    ORPHAN_RECEIPT = "orphan_receipt"    # only the receipt exists
    UNRECEIPTED_NPZ = "unreceipted_npz"  # only the NPZ exists


STABLE = (Out.NONE, Out.COMMITTED, Out.INCONSISTENT, Out.ORPHAN_RECEIPT, Out.UNRECEIPTED_NPZ)
RECOVERABLE = (Out.STAGING, Out.STAGED, Out.PROMOTING)

OUT_TRANSITIONS = {
    # Only NONE can stage without --force. Before promotion, abort returns
    # the run to its previous stable state.
    **{(state, "stage"): Out.STAGING for state in STABLE},
    (Out.STAGING, "post_checks_passed"): Out.STAGED,
    **{(active, "abort_to_" + target.value): target
       for active in (Out.STAGING, Out.STAGED) for target in STABLE},
    (Out.STAGED, "begin_promote"): Out.PROMOTING,
    (Out.PROMOTING, "commit"): Out.COMMITTED,
    (Out.PROMOTING, "lost"): Out.INCONSISTENT,
    # Record outside changes to stable files, including changed hashes.
    **{(old, "observed_" + new.value): new
       for old in STABLE for new in STABLE
       if old is not new or old in (Out.COMMITTED, Out.INCONSISTENT)},
}
OUT_MACHINE = ds.Machine("microglia_output", Out, Out.NONE, (), OUT_TRANSITIONS,
                         adopt_entries=tuple(state for state in STABLE if state is not Out.NONE))


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt_path(out):
    out = Path(out)
    return out.with_name(out.stem + ".receipt.json")


def output_state_path(out):
    out = Path(out)
    return out.with_name(out.stem + ".state.json")


def infer_output(out):
    """Classify a legacy pair using only its files. Return state and evidence."""
    out = Path(out)
    receipt = receipt_path(out)
    have_npz, have_receipt = out.exists(), receipt.exists()
    evidence = {"npz": have_npz, "receipt": have_receipt}
    if have_npz:
        evidence["npz_sha"] = file_sha256(out)
    if have_receipt:
        raw = receipt.read_bytes()
        evidence["receipt_sha"] = hashlib.sha256(raw).hexdigest()
    if not have_npz:
        return (Out.ORPHAN_RECEIPT if have_receipt else Out.NONE), evidence
    if not have_receipt:
        return Out.UNRECEIPTED_NPZ, evidence

    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        doc = None
    generated_sha = doc.get("generated_SHA256") if isinstance(doc, dict) else None
    evidence["receipt_generated_SHA256"] = generated_sha
    return (Out.COMMITTED if generated_sha == evidence["npz_sha"] else Out.INCONSISTENT), evidence


def observe_files(out, recorded=None, data=None):
    """Classify the files against their recorded state, or adopt legacy files.

    Once a state exists, a matching NPZ and receipt also need the two hashes
    of a recorded commit. A pair copied into place or edited outside the
    runtime stays INCONSISTENT until replaced.
    """
    observed, evidence = infer_output(out)
    if recorded is None or observed is not Out.COMMITTED:
        return observed, evidence
    data = data if isinstance(data, dict) else {}
    if (recorded is Out.COMMITTED and data.get("npz_sha") == evidence["npz_sha"]
            and data.get("receipt_sha") == evidence["receipt_sha"]):
        return Out.COMMITTED, evidence
    return Out.INCONSISTENT, {**evidence, "foreign_pair": True}


def output_state(out):
    """State name for a read-only consumer, or UNREADABLE for damaged records."""
    sf = ds.StateFile(output_state_path(out), OUT_MACHINE, recover=False)
    try:
        snap = sf.read_checked()
        if snap is None:
            if Path(sf.journal_path).exists():
                return "UNREADABLE"
            return infer_output(out)[0].name
        if snap.state in RECOVERABLE:
            return snap.state.name
        return observe_files(out, snap.state, snap.data)[0].name
    except (OSError, ds.DurableStateError):
        return "UNREADABLE"


def is_committed(out):
    """True when a reader can use this output as a complete, receipted pair."""
    return output_state(out) == Out.COMMITTED.name
