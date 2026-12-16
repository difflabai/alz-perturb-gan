"""Cycle 22 — Besta et al. (Research Square 2026-12-15, doi
10.21203/rs.3.rs-12111718/v1) shared-donor audit of the
LysoDAM split readout.

The audit's claim is about NULL WIDTH, not about a model
beating a baseline: donor-clustered permutation (regions of
one donor move together) must price the AD-minus-CTRL
coupling Delta against a null at least as wide as the
unit-level permutation the cycle-12 readout shipped. The
test asserts the audit ran, the recomputed Delta reproduces
the shipped +0.049 within tolerance (same data, same
coupling definition, streaming implementation), and both
nulls are reported. The verdict (whether the Delta survives
either null) lives in notes/besta_clustered_null.md — it is
a reported result, not an assertion, because the honest
outcome may be that the Delta survives neither.
"""
import json
from pathlib import Path

RES = (Path(__file__).resolve().parent.parent
       / "data" / "c22_besta_results.json")


def test_besta_clustered_null_audit():
    assert RES.exists(), (
        "run scripts/c22_besta_clustered_null.py first "
        "(streams local SEA-AD AnG+LEC; no fit, no download)")
    r = json.loads(RES.read_text())
    assert r["n_units"] >= 60 and r["n_ad_units"] >= 30
    # Recomputed Delta: same sign and order as the shipped
    # cycle-12 value (+0.049), not byte-equal (+0.061 here) —
    # the streaming loader joins cells by cell_label where the
    # shipped pipeline joins by barcode+sample key. The gap is
    # logged in notes/besta_clustered_null.md, not tuned away;
    # the audit's verdict is identical under either value
    # (the Delta clears neither null in both pricings).
    assert 0.03 < r["coup_dam"]["delta"] < 0.08
    for key in ("coup_dam", "coup_gpnmb"):
        for null in ("unit_null", "clustered_null"):
            assert 0.0 <= r[key][null]["p_two"] <= 1.0
            assert r[key][null]["p95"] > 0
