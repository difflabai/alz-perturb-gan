"""Exercise the gate, both outcome paths, and held-out data boundary on artificial data."""

import json

import h5py
import numpy as np
import pytest
import run_test as study
from scipy import sparse


def toy_release(tmp, opposite):
    # Exactly 60 targets and two batches. The perturbation along A vs B is either
    # perfectly reproduced in the second batch or reversed for the negative case.
    names = [f"KO{i:02d}" for i in range(60)]
    genes = names + ["A", "B"] + [f"G{i}" for i in range(2000)]
    columns = np.array([60, 61])
    batch = np.repeat(np.arange(2), 61 * 150)
    group = np.tile(np.repeat(np.arange(61), 150), 2)
    labels = np.asarray(names + ["INT"])[group]
    dose = np.where(group == 60, 0, group - 29)
    if opposite:
        dose[batch == 1] *= -1
    block = np.column_stack([80 + dose, 80 - dose])
    # Vary a third gene to separate the shifted profiles' angles (not only their lengths).
    extra = np.where(group == 60, 10, 14)
    values = np.column_stack([block, extra])
    matrix = sparse.csr_matrix(
        (
            values.ravel(),
            np.tile(np.r_[columns, 62], len(labels)),
            np.arange(0, 3 * len(labels) + 1, 3),
        ),
        shape=(len(labels), len(genes)),
    )
    path = tmp / "toy.h5ad"
    with h5py.File(path, "w") as f:
        obs, var, x = (f.create_group(k) for k in ("obs", "var", "X"))
        obs.attrs["_index"] = "barcode"
        var.attrs["_index"] = "symbol"
        var["symbol"] = np.array(genes, dtype="S")
        obs["barcode"] = np.array([f"cell{i}" for i in range(len(labels))], dtype="S")
        obs["target_gene"] = np.asarray(labels, dtype="S")
        obs["sequencing_batch"] = np.asarray(batch, dtype="S")
        x.attrs.update({"encoding-type": "csr_matrix", "shape": matrix.shape})
        x["data"], x["indices"], x["indptr"] = (
            matrix.data,
            matrix.indices,
            matrix.indptr,
        )
    sig = np.zeros(len(genes))
    sig[[60, 61, 62]] = [1.0, -1.0, 0.2]
    signature = tmp / "disease.npz"
    np.savez(signature, genes=genes, sig_seaad_Astrocyte=sig)
    return path, signature, labels, batch, names


@pytest.mark.parametrize("opposite", [True, False])
def test_holdout_stays_closed_until_predictions_exist(tmp_path, monkeypatch, opposite):
    data, signature, labels, batch, names = toy_release(tmp_path, opposite)
    monkeypatch.setattr(study, "SIGNATURE", signature)
    monkeypatch.setattr(study, "SIGNATURE_SHA", study.file_hash(signature))
    monkeypatch.setattr(study, "RELEASE_MD5", study.file_hash(data, "md5"))
    _, _, test = study.panel(labels, batch, set(names))
    test_mask = np.isin(labels, test)
    out = tmp_path / "result"
    touched = []
    original = study.Counts.selected

    def checked(self, rows, columns):
        if test_mask[rows].any():
            assert (out / "frozen_predictions.csv").exists()
            touched.append(True)
        return original(self, rows, columns)

    monkeypatch.setattr(study.Counts, "selected", checked)
    study.run(data, out)
    r = json.loads((out / "result.json").read_text())
    assert r["development_targets"] == 40 and r["test_targets"] == 20
    if opposite:
        assert r["outcome"] == "stop_repeatability"
        assert (
            not touched
            and not r["test_outcomes_opened"]
            and not r["neural_network_fits"]
        )
        assert not (out / "frozen_predictions.csv").exists()
    else:
        # All target features in the INT cells are identical, hence the predictor
        # is exactly tied despite excellent agreement between the measured ranks.
        assert r["repeatability"]["cosine"]["rho"] > 0.99
        assert r["outcome"] == "unseen_ranking_failed"
        assert touched and r["test_outcomes_opened"] and r["neural_network_fits"] == 3
        assert r["predictions_sha256"] == study.file_hash(
            out / "frozen_predictions.csv"
        )
        assert r["heldout"]["mlp"]["cosine"]["rho"] is None


def test_endpoint_matches_dense_reference_and_signed_distance(tmp_path):
    data, _, labels, batches, names = toy_release(tmp_path, False)
    dev = names[:8]
    readout = labels == "INT"
    cols = [62, 61, 60]
    reverse = np.array([-0.2, 1.0, -1.0])
    with h5py.File(data, "r") as f:
        x = f["X"]
        counts = study.Counts(x)
        actual = study.endpoints(
            counts, labels, batches, readout, dev, np.array(cols), reverse
        )
        dense = sparse.csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]), shape=counts.shape
        )
        for b in (0, 1):

            def bulk(mask, b=b):
                total = np.asarray(dense[mask & (batches == b)].sum(0)).ravel()
                return np.log1p(total[cols] * 1e4 / total.sum())

            ctrl = bulk(readout)
            for i, n in enumerate(dev):
                shift = bulk(labels == n) - ctrl
                proj = shift @ reverse / np.linalg.norm(reverse)
                np.testing.assert_allclose(
                    actual[b, i], [proj / np.linalg.norm(shift), proj], atol=1e-12
                )


def test_followup_uses_the_recorded_development_split(tmp_path):
    from outcomes.measure import load_development_split

    results = study.ROOT / "results"
    frozen = load_development_split(results)
    assert set(frozen["development"]).isdisjoint(frozen["test"])
    (tmp_path / "result.json").write_bytes((results / "result.json").read_bytes())
    # Mixing records from different runs must be detected before selecting cells.
    frozen["development"][0], frozen["test"][0] = (
        frozen["test"][0],
        frozen["development"][0],
    )
    (tmp_path / "split.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="recorded holdout run"):
        load_development_split(tmp_path)
