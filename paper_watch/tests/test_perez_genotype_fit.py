"""Check split, negative-control and decision semantics without private donor records."""
import numpy as np
import pandas as pd
import pytest

from alztest.perez import passes_gate, permute_dosages, run_once, split_donors  # run_once is the CLI hook


def test_donor_stratification_and_label_permutation():
    donors = np.array([f"d{i}" for i in range(93)])
    geno = {d: i % 3 for i, d in enumerate(donors)}
    counts = pd.Series([200] * 90 + [20] * 3, index=donors)
    train, test, rng = split_donors(counts, geno, 7)
    assert set(train).isdisjoint(test)
    assert len(train) == 72 and len(test) == 18
    assert set(train + test) == set(donors[:90])
    assert [sum(geno[d] == g for d in test) for g in (0, 1, 2)] == [6, 6, 6]
    cells = np.repeat(train, 2)
    shuffled = permute_dosages(cells, geno, rng)
    assert np.all(shuffled[::2] == shuffled[1::2])
    assert sorted(shuffled[::2]) == sorted(geno[d] for d in train)
    assert np.any(shuffled[::2] != [geno[d] for d in train])


@pytest.mark.parametrize("field,boundary", [
    ("ed_controlonly", 0.5), ("ed_shuffled", 0.5), ("ed_meanshift", 0.5), ("cos_model", 0.3),
])
def test_scientific_gate_requires_every_control_and_direction(field, boundary):
    row = dict(ed_model=0.5, ed_controlonly=0.6, ed_shuffled=0.6, ed_meanshift=0.6, cos_model=0.4)
    assert passes_gate(row)
    row[field] = boundary
    assert not passes_gate(row)


def test_variant_extraction_checks_alleles_and_omits_missing_calls():
    from alztest.data import read_bin1_variant

    cols = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\td"
    fields = "2\t127135234\t.\tC\t{}\t.\t.\t.\tDP:GT"
    lines = [cols, fields.format("G") + "\t10:1/1" * 4,
             fields.format("T") + "\t10:0|1\t10:./1\t10:1/1\t10:0/0"]
    assert read_bin1_variant(lines) == [("a", 1), ("c", 2), ("d", 0)]
    with pytest.raises(ValueError):
        read_bin1_variant(lines[:2])


def test_cis_uses_full_library_depth(tmp_path):
    import h5py
    from scipy.sparse import csr_matrix
    from alztest.perez import CIS, read_cis

    raw = np.array([[3, 1, 0, 6], [3, 1, 0, 96]])
    path = tmp_path / "counts.h5ad"
    with h5py.File(path, "w") as f:
        x = f.create_group("X")
        a = csr_matrix(raw)
        x.attrs.update({"encoding-type": "csr_matrix", "shape": a.shape})
        for field in ("indptr", "data", "indices"):
            x[field] = getattr(a, field)
        var = f.create_group("var")
        var.attrs["_index"] = "ids"
        var["ids"] = np.array([g[0] for g in CIS] + ["other"], dtype="S20")
    expected = np.log1p(raw[:, :3] * (10_000 / raw.sum(axis=1))[:, None])
    np.testing.assert_allclose(read_cis(path), expected, rtol=1e-6)


def test_paired_gap_weights_dosages_equally():
    from alztest.perez import bootstrap_donor_gap

    groups = [np.full(18, 1.0), np.full(5, -3.0)]
    record = bootstrap_donor_gap(groups, seed=11)
    assert record["model_minus_empirical_ed"] == -1.0
    assert record["paired_donor_bootstrap_ci95"] == [-1.0, -1.0]
    assert record["held_out_donors_by_dosage_1_2"] == [18, 5]



def test_paired_cpu_fits_produce_identical_predictions_and_restore_rng():
    torch = pytest.importorskip("torch")
    pytest.importorskip("particlegan")
    from alztest.harness import ConditionalPGAN, seeded_cpu_rng

    x = np.random.default_rng(3).normal(size=(120, 3))
    labels = np.repeat(np.arange(3), 40)
    rng_before = torch.random.get_rng_state().clone()
    draws = []
    for _ in range(2):
        with seeded_cpu_rng(11):
            gan = ConditionalPGAN(3, 3, seed=11)
            gan.fit(x, labels, steps=2)
            draws.append(gan.sample(1, 8, seed=19))
        assert torch.equal(torch.random.get_rng_state(), rng_before)
    np.testing.assert_array_equal(draws[0], draws[1])
