"""Validate a HypoAD run when its data are installed. The CLI reports the hypothesis gates."""
import pytest

from alztest.data import DataUnavailable
from alztest.hypoad_readout import hypothesis_checks, prepare, run_once


def test_hypoad_microglia_readout():
    try:
        data = prepare()
    except DataUnavailable as exc:
        pytest.skip(str(exc))
    results = [run_once(seed=s, data=data) for s in (0, 1, 2)]
    for result in results:
        assert result["model_p_exact"]
        assert set(result["fit_donors"]).isdisjoint(result["scored_donors"])
        assert (result["n_fit_ctrl_donors"], result["n_ctrl_heldout"], result["n_ad"]) == (3, 4, 6)
    print(hypothesis_checks(results))
