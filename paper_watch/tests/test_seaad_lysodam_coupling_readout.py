"""Explicit replay of the three original real-data scientific gates."""
import os

import pytest


def run_once(seed=0, steps=300):
    """Single-seed entry point for scripts/run_once.py."""
    from alztest.lysodam_seaad import run_once as pooled_readout

    return pooled_readout(seed=seed, steps=steps)


@pytest.mark.skipif(os.environ.get("ALZ_RUN_LYSODAM_SEAAD") != "1",
                    reason="set ALZ_RUN_LYSODAM_SEAAD=1 to replay the recorded hypothesis tests")
@pytest.mark.parametrize(("readout", "prefix"), [
    ("run_once", "rho_"), ("run_split", "rho_ad_"), ("run_gpnmb", "rho_"),
])
def test_historical_lysodam_gates(readout, prefix):
    from alztest import lysodam_seaad

    for seed in range(3):
        row = getattr(lysodam_seaad, readout)(seed=seed)
        assert row[prefix + "model"] > 0.3, row
        for arm in ("gauss", "lin", "shuffled"):
            assert row[prefix + "model"] > row[prefix + arm], row
