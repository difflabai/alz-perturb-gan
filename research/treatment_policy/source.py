"""Map randomized trial records to the two treatment choices and response endpoint."""

import sys
from pathlib import Path

original_path = sys.path.copy()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "participant_outcomes"))
from data import participants

sys.path[:] = original_path


def trial():
    frame = participants().set_index("key")
    return frame.assign(
        arm=frame.arm.map({0: "comparator", 1: "active"}),
        baseline=frame.baseline_adl,
        margin=frame.outcome - frame.baseline_adl,
        secondary=frame.later_adl - frame.baseline_adl,
        allowed_low=-frame.baseline_adl,
        allowed_high=78 - frame.baseline_adl,
    )[["arm", "baseline", "margin", "secondary", "allowed_low", "allowed_high"]]
