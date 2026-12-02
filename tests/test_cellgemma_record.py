"""Data-free checks of the measured screen and the P2-7 oracle in PR 45."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest


LANE = Path(__file__).resolve().parents[1] / "cellgemma-alz"
RUN = LANE / "run"


def test_measured_table_and_withdrawn_null():
    with (RUN / "archive/p2_screen_gene_shuffle.csv").open() as f:
        archived = list(csv.DictReader(f))
    with (RUN / "p2_screen.csv").open() as f:
        table = csv.DictReader(f)
        assert table.fieldnames == ["screen", "ko", "reversal_cosine"]
        measured = list(table)
    assert measured == [
        {key: row[key] for key in table.fieldnames}
        for row in archived
        if row["ko"] != "INT"
    ]
    assert len({(row["screen"], row["ko"]) for row in measured}) == len(measured) == 605

    astro = [row for row in archived if row["screen"] == "neuroko_astro_vs_seaad_astro"]
    deviations = [
        (float(row["reversal_cosine"]) - float(row["null_mean"]))
        / float(row["null_sd"])
        for row in astro
    ]
    assert len({row["ko"] for row in astro}) == 192
    assert sum(z > 3 for z in deviations) == 52
    assert sum(z < -3 for z in deviations) == 13


def test_measured_cosine_aligns_genes_and_excludes_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(LANE))
    from p2c_screen import screen

    # Only the top two shared signature genes (C and A) enter the cosine.
    bulks = {
        "INT": np.array([1, 2, 3]),
        "NT": np.array([1, 2, 3]),
        "KO": np.array([2, 80, 1]),
    }
    rows = screen(
        bulks,
        "INT",
        ["A", "B", "C"],
        np.array([0, 2, 99, -1]),
        ["B", "C", "missing", "A"],
        "astro",
        topk=2,
    )
    assert rows == [{"screen": "astro", "ko": "KO", "reversal_cosine": 1.0}]


def test_oracle_depends_on_held_knockout_cells(monkeypatch):
    monkeypatch.syspath_prepend(str(LANE))
    from p2_embed_pgan import oracle_conditions

    labels = np.repeat([0, 1, 2, 3], 2)
    cells = np.random.default_rng(8).normal(size=(len(labels), 2))
    train = [0, 1, 2]
    known, held = oracle_conditions(cells, labels, train, held=3, ctrl=0)
    cells[labels == 3] += [2.0, -1.0]
    known_again, changed = oracle_conditions(cells, labels, train, held=3, ctrl=0)
    for ko in train:
        np.testing.assert_array_equal(known[ko], known_again[ko])
    assert not np.allclose(held, changed)
    with pytest.raises(ValueError, match="requires measured cells"):
        oracle_conditions(
            cells[labels != 3], labels[labels != 3], train, held=3, ctrl=0
        )


@pytest.mark.parametrize(
    "assay,count,baseline,model",
    [
        ("neuroko_astro", 11, 0.607, 0.358),
        ("gse289721", 6, 0.424, 0.262),
    ],
)
def test_zero_shot_record(assay, count, baseline, model):
    scores = json.loads((RUN / "scores.json").read_text())["results"]
    rows = [row for key, row in scores.items() if key.split(":")[0] == assay]
    assert len(rows) == count
    assert round(mean(row["pearson_base"] for row in rows), 3) == baseline
    assert round(mean(row["pearson_cellgemma"] for row in rows), 3) == model
