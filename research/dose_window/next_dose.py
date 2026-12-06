"""Choose the next measured concentration needed to resolve a two-dose crossing."""

import argparse
import itertools
import json

import numpy as np
from prepare import ANCHORS, DESIGN, DOSES, MISSING
from score import first_crossing, verify_crossing


def next_dose(anchors, readings):
    if len(anchors) != len(ANCHORS) or not np.isfinite(anchors).all():
        raise ValueError(
            "supply four finite anchor responses in increasing concentration order"
        )
    threshold = DESIGN["threshold"]
    anchor_states = {
        i: value <= threshold for i, value in zip(ANCHORS, anchors, strict=True)
    }
    known = {}
    for dose, response in readings:
        if not np.isfinite([dose, response]).all():
            raise ValueError(
                "interior readings require finite concentrations and responses"
            )
        indices = [i for i in MISSING if np.isclose(DOSES[i], dose, rtol=1e-8, atol=0)]
        if len(indices) != 1:
            raise ValueError(
                f"choose an interior concentration from {DOSES[MISSING].tolist()}"
            )
        i = indices[0]
        if i in known:
            raise ValueError(
                "supply each measured concentration once, after summarizing replicates"
            )
        known[i] = response <= threshold
    try:
        first, _ = verify_crossing(anchor_states, known.__getitem__, MISSING)
    except KeyError as absent:
        return {"action": "measure", "next_uM": float(DOSES[absent.args[0]])}
    if first < 0:
        return {"action": "complete", "two_dose_crossing": False}
    return {
        "action": "complete",
        "two_dose_crossing": True,
        "first_uM": float(DOSES[first]),
        "second_uM": float(DOSES[first + 1]),
    }


def check():
    for bits in itertools.product([False, True], repeat=7):
        values = np.where(bits, DESIGN["threshold"], DESIGN["threshold"] + 1.0)
        expected = first_crossing(np.array(bits))
        for mask in itertools.product([False, True], repeat=3):
            known = {
                DOSES[i]: values[i]
                for i, measured in zip(MISSING, mask, strict=True)
                if measured
            }
            for _ in range(4):
                result = next_dose(values[ANCHORS], known.items())
                if result["action"] == "complete":
                    break
                d = result["next_uM"]
                if d in known:
                    raise AssertionError("repeated an existing measurement")
                known[d] = values[DOSES.tolist().index(d)]
            if (
                result["action"] != "complete"
                or result["two_dose_crossing"] != (expected >= 0)
                or (
                    expected >= 0
                    and (result["first_uM"], result["second_uM"])
                    != (DOSES[expected], DOSES[expected + 1])
                )
            ):
                raise AssertionError(
                    "partial measurements failed to recover the earliest pair"
                )
    print("Verified 1,024 complete or partial seven-dose scenarios.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--anchors",
        type=float,
        nargs=4,
        metavar="RESPONSE",
        help=f"responses at {DOSES[ANCHORS].tolist()} µM, in this order",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="verify every response pattern with all subsets of interior readings",
    )
    p.add_argument(
        "--reading",
        nargs=2,
        type=float,
        action="append",
        default=[],
        metavar=("DOSE_UM", "RESPONSE"),
        help="a previously measured interior concentration and response; may repeat",
    )
    args = p.parse_args()
    if args.self_test:
        check()
    else:
        try:
            print(json.dumps(next_dose(args.anchors, args.reading), indent=2))
        except ValueError as error:
            p.error(str(error))
