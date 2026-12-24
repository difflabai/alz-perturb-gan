"""Challenge CLEC5A with recovery-matched genes and subtype decomposition.

The second implementation reads raw HDF5 row blocks. It uses no SciPy sparse
matrix operations, donor utilities or derived diagnosis from the first read.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from external import boot
from metrics import SEED
from prepare import check
from psychad_source import verify
from score import read_split, write_csv

FEATURE = "ENSG00000258227"
PRIMARY = "Alzheimer vs control"


def category(x):
    codes = x["codes"][:]
    check(codes.min() >= 0, "Missing label")
    return x["categories"].asstr()[:][codes]


def independently_read(path):
    with h5py.File(verify(path), "r") as f:
        genes = category(f["var"]["feature_name"])
        pos = int(np.flatnonzero(f["var"]["feature_id"].asstr()[:] == FEATURE).item())
        check(genes[pos] == "CLEC5A", "Gene mismatch")
        obs = f["obs"]
        check(
            obs["is_primary_data"][:].all()
            and set(category(obs["cell_type"])) == {"microglial cell"},
            "Unexpected cell source",
        )
        ids, donor = np.unique(category(obs["donor_id"]), return_inverse=True)
        n = np.bincount(donor)

        def by_person(key):
            label = category(obs[key])
            first = np.unique(donor, return_index=True)[1]
            check((label[first][donor] == label).all(), "Inconsistent metadata")
            return label[first]

        sex = by_person("sex")
        disease = by_person("disease")
        case = disease == "dementia || Alzheimer disease"
        control = disease == "normal"
        check((case.sum(), control.sum()) == (325, 260), "Unexpected diagnoses")

        x = f["X"]
        ptr = x["indptr"][:]
        size = np.diff(ptr)
        check(size.min() > 0 and len(size) == len(donor), "Empty row")
        detected = np.zeros((len(ids), len(genes)), dtype=np.float64)
        value = np.zeros_like(detected)
        for i in range(0, len(size), 1024):
            j = min(i + 1024, len(size))
            sl = slice(ptr[i], ptr[j])
            index, count = x["indices"][sl], x["data"][sl].astype(np.float64)
            total = np.add.reduceat(count, ptr[i:j] - ptr[i])
            check((total > 0).all(), "Empty library")
            # Each positive column should appear just once per row.
            ascending = index[1:] > index[:-1]
            ascending[ptr[i + 1 : j] - ptr[i] - 1] = True
            check(ascending.all(), "Unsorted or duplicated entries")
            rows = np.repeat(donor[i:j], size[i:j])
            np.add.at(detected, (rows, index), count > 0)
            y = np.log1p(1e4 * count / np.repeat(total, size[i:j]))
            np.add.at(value, (rows, index), y)
    return genes, pos, case, control, sex, detected / n[:, None], value / n[:, None]


def split_controls(control, sex):
    rng = np.random.default_rng(SEED)
    reference = np.zeros_like(control)
    for label in sorted(set(sex)):
        sample = rng.permutation(np.flatnonzero(control & (sex == label)))
        reference[sample[: len(sample) // 2]] = True
    test = control & ~reference
    check(not (reference & test).any() and (reference | test == control).all(), "Split")
    return reference, test


def match_panel(genes, pos, d, y, n=100):
    unique = Counter(genes)
    allowed = np.array([unique[g] == 1 and len(g) > 0 for g in genes])
    allowed &= (d > 0) & (y > 0)
    check(allowed[pos] and allowed.sum() > n, "Unmatched marker")
    allowed[pos] = False
    delta = np.full(len(genes), np.inf)
    delta[allowed] = np.hypot(np.log(d[allowed] / d[pos]), np.log(y[allowed] / y[pos]))
    order = np.argsort(delta, kind="stable")[:n]
    return order, delta[order]


def product(a, b, sum_a, sum_b):
    """Symmetric difference of products, a and b are category frequencies."""
    if min(a, b) <= 0:
        return {
            "frequency": None,
            "intensity": None,
            "unassigned": float(sum_a - sum_b),
        }
    p, q = sum_a / a, sum_b / b
    f = float((a - b) * (p + q) / 2)
    t = float((p - q) * (a + b) / 2)
    check(np.isclose(f + t, sum_a - sum_b, atol=1e-10), "Product reconstruction")
    return {"frequency": f, "intensity": t, "unassigned": 0.0}


def decomposition(a, b):
    stages = np.r_[a["stage"], b["stage"]]
    donors = np.r_[a["donor"], b["donor"] + len(a["stage"])]
    label = np.r_[a["subtype"], b["subtype"]]
    ix = int(np.flatnonzero(a["genes"] == "CLEC5A").item())
    raw = np.vstack([a["counts"], b["counts"]])
    y = np.log1p(1e4 * raw[:, ix].astype(float) / raw.sum(1, dtype=float))
    weight = 1 / np.bincount(donors)[donors]

    def group(stage):
        v = weight * (stages[donors] == stage)
        v = v / v.sum()
        return np.bincount(label, v, minlength=6), np.bincount(
            label, v * y, minlength=6
        )

    p, x = group(3)
    q, z = group(0)
    contributions = [product(*v) for v in zip(p, q, x, z)]
    totals = {k: sum(c[k] or 0 for c in contributions) for k in contributions[0]}
    check(np.isclose(x.sum() - z.sum(), sum(totals.values())), "Bad subtype sum")
    totals["difference"] = float(x.sum() - z.sum())
    totals["supported_types"] = sum(c["frequency"] is not None for c in contributions)
    return totals


def panel_results(genes, pos, case, control, sex, d, y):
    ref, test = split_controls(control, sex)
    ix, score = match_panel(genes, pos, d[ref].mean(0), y[ref].mean(0))
    rows = [
        {"rank": r, "reference_symbol": genes[k], "log_distance": float(s)}
        for r, (k, s) in enumerate(zip(ix, score), 1)
    ]
    report = {
        "reference_controls": int(ref.sum()),
        "test_controls": int(test.sum()),
        "cases": int(case.sum()),
        "genes": len(ix),
    }
    for key, data in [("log", y), ("detected", d)]:
        a = data[:, pos]
        panel = data[:, ix]
        z = a - panel.mean(1)
        base = float(a[case].mean() - a[test].mean())
        change = panel[case].mean(0) - panel[test].mean(0)
        residual = float(z[case].mean() - z[test].mean())
        check(np.isclose(base - change.mean(), residual), "Panel averaging failed")
        lo, hi = boot(z[case], z[test])
        report[key] = {
            "marker": base,
            "reference_panel": float(change.mean()),
            "residual": residual,
            "lo": lo,
            "hi": hi,
            "rank_of_101": int(1 + (change > base).sum()),
        }
    return report, rows


def run(inputs, psychad, out):
    with (out / "marker.csv").open() as f:
        records = {
            (r["cohort"], r["comparison"], r["measure"]): r for r in csv.DictReader(f)
        }
    genes, pos, case, ctrl, sex, d, y = independently_read(psychad)
    error = max(
        abs(
            float(records["PsychAD", PRIMARY, key][symbol]) - float(data[i, pos].mean())
        )
        for key, data in (("log", y), ("detected", d))
        for i, symbol in [(case, "a"), (ctrl, "b")]
    )
    check(error < 1e-7, "Primary independent read disagrees")
    p, q, x, z = [float(data[i, pos].mean()) for data in (d, y) for i in (case, ctrl)]
    psych = dict(
        detected_case=p,
        detected_control=q,
        intensity_case=x / p,
        intensity_control=z / q,
        difference=x - z,
        **product(p, q, x, z),
    )
    panel, rows = panel_results(genes, pos, case, ctrl, sex, d, y)
    stats = {
        "psychad_max_error": error,
        "psychad_detection": psych,
        "matched_panel": panel,
    }
    if inputs is not None:
        sea = decomposition(*read_split(inputs, "original")[:2])
        check(
            np.isclose(
                sea["difference"],
                float(records["SEA-AD", "High vs Not AD", "log"]["difference"]),
            ),
            "SEA-AD total mismatch",
        )
        stats["seaad_subtypes"] = sea
    write_csv(out / "reference_panel.csv", rows)
    text = json.dumps(stats, indent=2, allow_nan=False)
    (out / "marker_checks.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "psychad", "out"):
        p.add_argument("--" + name, required=name != "inputs", type=Path)
    run(**vars(p.parse_args()))
