"""The PsychAD receipt describes the H5AD produced by the same fetch."""
import fcntl
import hashlib
import json
import os
from pathlib import Path

import pytest

from paper_watch.alztest.data import load_psychad, load_psychad_with_digest
from paper_watch.scripts.fetch_psychad import publish


class Matrix:
    def __init__(self, payload):
        self.payload = payload

    def write_h5ad(self, path, **kwargs):
        path.write_bytes(self.payload)


def test_interrupted_publication_never_pairs_new_data_with_an_old_receipt(tmp_path, monkeypatch):
    path = tmp_path / "psychad-mssm-microglia.h5ad"
    sidecar = path.with_suffix(".receipt.json")

    publish(tmp_path, Matrix(b"first"), {"release": 1})
    replace = Path.replace

    def interrupt_before_receipt(staged, target):
        if target == sidecar:
            reader = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
            finally:
                os.close(reader)
            raise OSError("receipt publication interrupted")
        return replace(staged, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_before_receipt)
        with pytest.raises(OSError, match="interrupted"):
            publish(tmp_path, Matrix(b"second"), {"release": 2})
    assert path.read_bytes() == b"second"
    assert not sidecar.exists()
    with pytest.raises(ValueError, match="incomplete PsychAD publication"):
        load_psychad(path)

    receipt = publish(tmp_path, Matrix(b"second"), {"release": 2})
    assert json.loads(sidecar.read_text()) == receipt == {
        "release": 2, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_loader_supports_legacy_files_and_verifies_managed_bytes(tmp_path):
    ad = pytest.importorskip("anndata")
    import numpy as np

    path = tmp_path / "psychad-mssm-microglia.h5ad"
    matrix = ad.AnnData(X=np.array([[3, 1]]))
    matrix.write_h5ad(path)
    assert load_psychad(path).X.tolist() == [[3, 1]]

    receipt = publish(tmp_path, matrix, {"release": 2})
    loaded, digest = load_psychad_with_digest(path)
    assert loaded.X.tolist() == [[3, 1]] and digest == receipt["sha256"]
    path.with_suffix(".receipt.json").write_text(json.dumps(dict(receipt, sha256="stale")))
    with pytest.raises(ValueError, match="SHA-256"):
        load_psychad(path)
