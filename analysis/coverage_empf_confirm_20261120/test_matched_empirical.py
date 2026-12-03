"""The post-hoc comparison consumes completed scores from the frozen confirmation."""
import json

import pytest

import matched_empirical as matched


def test_incomplete_analysis_cannot_start_comparison(tmp_path, monkeypatch):
    (tmp_path / "completion").mkdir()
    (tmp_path / "completion/analysis.json").write_text('{"status": "INCOMPLETE"}')
    monkeypatch.setattr(matched, "HERE", tmp_path)
    with pytest.raises(ValueError, match="COMPLETE confirmation"):
        matched.compare(tmp_path, None)


@pytest.mark.parametrize(("overrides", "error"), [
    ({"status": "partial"}, "completed non-pilot"),
    ({"confirmation_fit": False}, "completed non-pilot"),
    ({"seed": 1}, "different fold or seed"),
    ({"fold": 0}, "different fold or seed"),
    ({"hashes": {"experiment_manifest_sha256": "other"}}, "frozen scoring sources"),
])
def test_comparison_rejects_unrelated_score_before_replaying_its_reference(tmp_path, overrides, error):
    # Fold 1 / seed 0 is the first non-pilot fit in the committed analysis.
    path = tmp_path / "coverage_empf_confirm_20261120/scores/fold1/seed0/score.json"
    path.parent.mkdir(parents=True)
    pin = json.loads(matched.confirmation.PIN.read_text())
    score = {"status": "scored", "confirmation_fit": True, "fold": 1, "seed": 0,
             "hashes": {"experiment_manifest_sha256": matched.confirmation.scoring_digest(pin)}}
    path.write_text(json.dumps(score | overrides))
    with pytest.raises(ValueError, match=error):
        matched.compare(tmp_path, None)
