"""The held-out learning-rate fit runs only after validation and refinement finish."""
import pytest

from alztest.neuroko_lr import RATES, finer_rates, refined_selection, selected_rate


def receipt(scores, group="Screen1_0"):
    rows = [{"base_rate": rate, "mean_energy_distance": value} for rate, value in sorted(scores.items())]
    return {"stage": "validation", "held_out_group": group, "rates": rows, "selected_rate": selected_rate(rows)}


def coarse():
    return {rate: abs(rate - 0.028) + 1 for rate in RATES}


def test_heldout_refuses_a_coarse_only_validation():
    with pytest.raises(ValueError, match="run the refine stage"):
        refined_selection(receipt(coarse()), "Screen1_0")


def test_heldout_uses_the_refined_selection():
    scores = coarse()
    lower, upper = finer_rates(receipt(scores)["rates"])
    scores.update({lower: 0.5, upper: 2.0})
    assert refined_selection(receipt(scores), "Screen1_0") == lower


def test_heldout_refuses_an_incomplete_coarse_grid_or_another_group():
    scores = coarse()
    del scores[RATES[-1]]
    with pytest.raises(ValueError, match="run the validation stage"):
        refined_selection(receipt(scores), "Screen1_0")
    with pytest.raises(ValueError, match="own validation receipt"):
        refined_selection(receipt(coarse(), "Screen1_1"), "Screen1_0")


def test_heldout_refuses_a_selection_that_disagrees_with_its_scores():
    scores = coarse()
    scores.update(dict.fromkeys(finer_rates(receipt(scores)["rates"]), 3.0))
    tuning = receipt(scores)
    tuning["selected_rate"] = RATES[0]
    with pytest.raises(ValueError, match="differs from its rate scores"):
        refined_selection(tuning, "Screen1_0")


def test_heldout_refuses_an_exploratory_rate_that_wins():
    scores = coarse()
    scores.update(dict.fromkeys(finer_rates(receipt(scores)["rates"]), 2.0))
    scores[1.0] = 0.2
    with pytest.raises(ValueError, match="outside the coarse grid and its refinement"):
        refined_selection(receipt(scores), "Screen1_0")


def test_a_failed_refinement_is_an_attempt_but_an_unscored_row_is_incomplete():
    scores = coarse()
    lower, upper = finer_rates(receipt(scores)["rates"])
    scores[upper] = 2.0
    tuning = receipt(scores)
    attempt = {"base_rate": lower, "error": "non-finite generated samples"}
    tuning["rates"].append(attempt)
    assert refined_selection(tuning, "Screen1_0") == tuning["selected_rate"]
    del attempt["error"]
    with pytest.raises(ValueError, match="incomplete or conflicting"):
        refined_selection(tuning, "Screen1_0")


@pytest.mark.parametrize("stage,group", [("heldout", "Screen1_0"), ("validation", "Screen1_3")])
def test_refine_does_not_relabel_a_foreign_validation(tmp_path, monkeypatch, stage, group):
    import json
    from types import SimpleNamespace
    import numpy as np
    from alztest import neuroko_lr

    panel = SimpleNamespace(groups=np.array(neuroko_lr.GROUPS["iNeurons"]))
    args = SimpleNamespace(stage="refine", seed=0, output=tmp_path)
    config = {"steps": 300}
    monkeypatch.setattr(neuroko_lr, "experiment_config", lambda *args: config)
    _, _, split = neuroko_lr.validation_split(panel, "Screen1_0", [])
    cached = dict(receipt(coarse(), group), stage=stage, config=config, split=split, seed=0)
    (tmp_path / "Screen1_0-validation.json").write_text(json.dumps(cached))
    with pytest.raises(ValueError, match="own validation receipt"):
        neuroko_lr.evaluate_group(args, [], panel, "Screen1_0", "cpu")


def test_concurrent_partial_grids_merge_in_one_validation_receipt(tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    import numpy as np
    from alztest import neuroko_lr

    panel = SimpleNamespace(groups=np.array(neuroko_lr.GROUPS["iNeurons"]))
    args = dict(stage="validation", seed=0, steps=300, output=tmp_path)
    first_rate, second_rate = RATES[:2]
    first_inside, second_lock_attempt = Event(), Event()
    flock = neuroko_lr.fcntl.flock

    def observe_lock(fd, op):
        if first_inside.is_set():
            second_lock_attempt.set()
        return flock(fd, op)

    def compare(panel, conditions, fit, observed, rates, steps, seed, device):
        if rates == [first_rate]:
            first_inside.set()
            assert second_lock_attempt.wait(5)
        return dict(fit_cells={}, scored_cells={}, empirical_scores={},
                    rates=[dict(base_rate=r, mean_energy_distance=r) for r in rates])

    monkeypatch.setattr(neuroko_lr.fcntl, "flock", observe_lock)
    monkeypatch.setattr(neuroko_lr, "experiment_config", lambda *args: {"steps": 300})
    monkeypatch.setattr(neuroko_lr, "compare_rates", compare)
    monkeypatch.setattr(neuroko_lr.torch.cuda, "get_device_name", lambda _: "test")
    with ThreadPoolExecutor(2) as pool:
        def submit(rate):
            return pool.submit(neuroko_lr.run_group, SimpleNamespace(rates=[rate], **args),
                               [], panel, "Screen1_0", "cpu")
        first = submit(first_rate)
        assert first_inside.wait(5)
        second = submit(second_rate)
        first.result()
        second.result()

    saved = json.loads((tmp_path / "Screen1_0-validation.json").read_text())
    assert [row["base_rate"] for row in saved["rates"]] == [first_rate, second_rate]
    assert saved["selected_rate"] == first_rate
