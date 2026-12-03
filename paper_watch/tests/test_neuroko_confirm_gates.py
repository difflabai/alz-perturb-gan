"""Holdout confirmation runs only the candidate that the frozen selection advanced."""
import importlib
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def replication(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import neuroko_matched_rate_replication as module

    calls = []
    monkeypatch.setattr(module, "confirm_candidate", lambda args, decision, trial, seeds, **_: calls.append(
        (trial["name"], seeds[0], seeds[-1])))
    return module, calls


def run(module, monkeypatch, tmp_path, rates):
    monkeypatch.setattr(sys, "argv", ["prog", "--data", str(tmp_path), "--wheels", str(tmp_path),
                                      "--output", str(tmp_path), "--stage", "confirm", "--rates", rates])
    module.main()


def freeze(tmp_path, module, rates, advances=True):
    trial, rule = (module.EMPF_RATES, module.EMPF_RULE) if rates == "empf" else (module.TRIAL, module.RULE)
    _, arms = module.comparison(trial, rates == "empf")
    (tmp_path / "search.json").write_text(json.dumps(
        dict(rule=rule, arms=arms, seeds=module.SEEDS, groups=list(module.GROUPS))))
    (tmp_path / "selection.json").write_text(json.dumps(
        {"trial": trial, "advances": advances, "winner": trial["name"] if advances else None}))


@pytest.mark.parametrize("rates, seeds", [("seed15", (180, 195)), ("empf", (196, 211))])
def test_confirm_runs_the_candidate_that_advanced(replication, monkeypatch, tmp_path, rates, seeds):
    module, calls = replication
    freeze(tmp_path, module, rates)
    run(module, monkeypatch, tmp_path, rates)
    trial = module.EMPF_RATES if rates == "empf" else module.TRIAL
    assert calls == [(trial["name"], *seeds)]


@pytest.mark.parametrize("searched, requested", [("seed15", "empf"), ("empf", "seed15")])
def test_confirm_refuses_a_selection_made_for_the_other_rates(replication, monkeypatch, tmp_path,
                                                              searched, requested):
    module, calls = replication
    freeze(tmp_path, module, searched)
    with pytest.raises(ValueError, match="differs from.*search.json"):
        run(module, monkeypatch, tmp_path, requested)
    assert calls == []


def test_confirm_still_refuses_a_candidate_that_did_not_advance(replication, monkeypatch, tmp_path):
    module, calls = replication
    freeze(tmp_path, module, "seed15", advances=False)
    with pytest.raises(ValueError):
        run(module, monkeypatch, tmp_path, "seed15")
    assert calls == []


@pytest.mark.parametrize("study", ["neuroko_stratified", "neuroko_transport_scale", "neuroko_role_factorial",
                                 "neuroko_rate_noise", "neuroko_matched_rate_replication"])
def test_confirmation_requires_its_frozen_search(study, monkeypatch, tmp_path):
    """Exercise both CLI stages without reading cells or training a model."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module(study)
    cli = ["prog", "--data", str(tmp_path), "--wheels", str(tmp_path), "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", cli)

    class SearchStarted(Exception):
        pass

    def stop_at_fit(*args, **kwargs):
        raise SearchStarted

    monkeypatch.setattr(module, "evaluate", stop_at_fit)
    with pytest.raises(SearchStarted):
        module.main()
    path = tmp_path / "search.json"
    protocol = json.loads(path.read_text())
    trial = next(iter(protocol["trials"].values())) if "trials" in protocol else module.TRIAL
    (tmp_path / "selection.json").write_text(json.dumps(dict(advances=True, winner=trial["name"], trial=trial)))
    calls = []
    monkeypatch.setattr(module, "confirm_candidate", lambda args, selection, chosen, *a, **kw: calls.append(chosen))
    monkeypatch.setattr(sys, "argv", [*cli, "--stage", "confirm"])
    module.main()
    assert calls == [trial]
    path.write_text(json.dumps(dict(protocol, rule="another study")))
    with pytest.raises(ValueError, match="differs from.*search.json"):
        module.main()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        module.main()
    assert not path.exists()
    assert calls == [trial]


@pytest.mark.parametrize("damage", ["short_followup", "wrong_winner"])
def test_retuning_rechecks_the_shortlisted_training_scores_before_holdout(tmp_path, monkeypatch, damage):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import retune_neuroko_v12 as study

    protocol, count = study.search_protocol("latent-noise")
    candidates = protocol["candidates"]
    screen = {name: [i + 1.0] * 3 for i, name in enumerate(candidates)}
    followup = {name: screen[name] * 2 for name in study.shortlist(screen, count)}
    selection = study.selection_from_scores(screen, followup, candidates, count)
    if damage == "short_followup":
        followup[selection["winner"]].pop()
    else:
        selection["winner"] = next(name for name in followup if name != selection["winner"])
    (tmp_path / "search.json").write_text(json.dumps(protocol))
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="follow-up seeds|selection differs"):
        study.confirmation(SimpleNamespace(output=tmp_path, companion=None))
    assert not (tmp_path / "freeze.json").exists()
