"""Check the confirmation gates against the record committed before the first new fit was scored."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "analysis/coverage_empf_confirm_20261120"
# PR #32, commit 69e7aa6. The pilot had already been replayed at this point.
FREEZE_SHA256 = "fbdcaaf68fa78948a208d8aecda6ef1224d50c554186afd46d5929c32ada91ff"
# Commit c59c2fa included the reviewed sources, their pins, and the locked declarations.
MANIFEST_SHA256 = "7ee457c037d508ab48b22efebf67bfbb9d54c480559f48d26ef7faf949ed8c46"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_original_freeze_and_manifest():
    assert sha256(STUDY / "gate_freeze.json") == FREEZE_SHA256
    assert sha256(STUDY / "source_manifest.json") == MANIFEST_SHA256


def test_scoring_sources_match_first_score_record():
    freeze = json.loads((STUDY / "gate_freeze.json").read_text())
    manifest = json.loads((STUDY / "source_manifest.json").read_text())
    assert freeze["guards"]["analyze.py"] == freeze["guards"]["score.py"]
    assert freeze["analysis_sources"] == manifest["analysis_sources"]

    score_key = (STUDY / "score.py").relative_to(ROOT).as_posix()
    protocol_key = (STUDY / "PROTOCOL.md").relative_to(ROOT).as_posix()
    assert freeze["score_py_sha256"] == manifest["execution_sources"][score_key]

    pins = {
        **freeze["analysis_sources"],
        score_key: freeze["score_py_sha256"],
        protocol_key: manifest["execution_sources"][protocol_key],
    }
    for filename, expected in pins.items():
        assert sha256(ROOT / filename) == expected, filename
