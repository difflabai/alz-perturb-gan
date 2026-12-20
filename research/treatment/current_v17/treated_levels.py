"""Test how often doses agree when their vehicle reference is shared or separate."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import treated_score as p

LAB = p.ROOT / "neural"
sys.path.insert(0, str(LAB))
import matrix as archive


def load(counts, dictionary):
    archive.check_inputs()
    if (
        archive.digest(counts) != archive.RAW
        or archive.digest(dictionary)
        != "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed"
    ):
        raise ValueError("Unregistered input")
    ref, _ = p.axes()
    h = pd.read_csv(dictionary, sep="\t", dtype=str, keep_default_na=False)
    q = h[h.status.eq("Approved") & h.ensembl_gene_id.ne("")]
    names = (
        q[~q.duplicated("ensembl_gene_id", keep=False)]
        .set_index("ensembl_gene_id")
        .symbol
    )
    if not names.is_unique:
        raise ValueError("Nonunique symbol")
    raw = pd.read_csv(
        counts,
        sep="\t",
        dtype={"sample_name": "category", "gene_id": "category", "count": "int64"},
    )
    raw["gene_id"] = raw.gene_id.cat.rename_categories(lambda v: v.partition(".")[0])
    if (
        len(raw) != 8879947
        or raw.isna().any().any()
        or raw["count"].min() < 1
        or raw.duplicated(["sample_name", "gene_id"]).any()
    ):
        raise ValueError("Count matrix changed")
    totals = raw.groupby("sample_name", observed=True)["count"].sum().sort_index()
    totals.index = totals.index.astype(object)
    meta = pd.read_csv(LAB / "plates.csv", float_precision="round_trip")
    coverage = archive.select(totals, meta)
    archive.save("coverage.csv", coverage, True)
    kept = coverage[coverage.reason.eq("retained")].set_index(
        "well", verify_integrity=True
    )
    selected = raw[raw.sample_name.isin(meta.well)]
    t = (
        selected.pivot(index="sample_name", columns="gene_id", values="count")
        .fillna(0)
        .loc[kept.index]
    )
    stored = pd.read_csv(LAB / "counts.csv.gz", index_col=0)
    pd.testing.assert_index_equal(kept.index, stored.index)
    np.testing.assert_array_equal(t[stored.columns], stored)
    np.testing.assert_array_equal(t.sum(1), kept.total)
    old = p.read(p.ROOT / "levels/genes.csv")
    if len(old) != 978 or not old.ensembl_id.is_unique:
        raise ValueError("Gene set changed")
    ids = names.index[names.isin(ref.index) & names.index.isin(t.columns)].sort_values()
    a = ref.loc[names[ids], list(p.SOURCES)].to_numpy()
    matrix = np.log2(1 + t[ids].div(kept.total, axis=0) * 1e6)
    return kept, matrix, a, p.panels(ids, pd.Index(old.ensembl_id))


def make(values, axes):
    x = values - values.mean(axis=1, keepdims=True)
    q = axes - axes.mean(axis=0)
    length = np.linalg.norm(q, axis=0)
    if (length < 1e-12).any():
        raise ValueError("Flat profile")
    return x @ x.T, -x @ (q / length)


def score(state, w):
    gram, project = state
    norm = np.einsum("ij,ij->i", w @ gram, w)
    if (norm <= 1e-15).any():
        raise ValueError("Flat response")
    return w @ project / np.sqrt(norm[:, None])


def paired(state, first, second, ref1, ref2):
    def one(ids, reference):
        z = ids - reference.mean(1, keepdims=True)
        n, m, r = z.shape
        well = score(state, z.reshape(-1, r)).reshape(n, m, -1)
        mean = score(state, z.mean(1))
        return mean, well.min(axis=1)

    a, lo = one(first, ref1)
    b, hi = one(second, ref2)
    return {
        "low": a,
        "high": b,
        "well_low": lo,
        "well_high": hi,
        "same_sign": (a > 0) == (b > 0),
        "both": (a > 0) & (b > 0),
        "every": (lo > 0) & (hi > 0),
    }


def vehicle_null(controls, a, b, repeats=10000):
    n = len(controls[0])
    if n - a - b < 3:
        return None
    order = np.argsort(np.random.default_rng(p.SEED).random((repeats, n)), axis=1)
    h = np.eye(n)[order]
    ref = h[:, a + b :]
    return paired(controls, h[:, :a], h[:, a : a + b], ref, ref)


def register(t):
    reagents = p.read(LAB / "reagents.csv").set_index(
        ["plate", "drug"], verify_integrity=True
    )
    ranked = p.read(LAB / "fixed.csv")
    ranked = ranked[ranked.role.eq("listed") & ranked.direct_both.ne("")]
    if len(ranked) != 8:
        raise ValueError("Check ranked set")
    exp = pd.read_csv(LAB / "exposure.csv", float_precision="round_trip")
    exposures = []
    for r in exp.itertuples():
        if pd.isna(r.low) or pd.isna(r.high):
            continue
        exposures.append((r.plate, r.drug, r.low, r.high, r.source))
    registry = [(pl, drug, 1.0, 10.0, "common") for pl, drug in reagents.index]
    for pl, drug, lo, hi, source in registry + exposures:
        if not (lo > 0 and hi >= lo * 2):
            raise ValueError("Unmatched amounts")
        cols = t.plate.eq(pl) & t.drug.eq(drug)
        rows = [t.index[cols & t.level_uM.eq(v)] for v in (lo, hi)]
        a, b = map(len, rows)
        code = reagents.loc[pl, drug]
        yield (
            {
                "plate": pl,
                "drug": drug,
                "comparison": source,
                "low_uM": lo,
                "high_uM": hi,
                "low_n": a,
                "high_n": b,
                "previous": bool(
                    ((ranked.key == code.key) & (ranked.plate == pl)).any()
                ),
                "identity": code.identity,
                "inchikey": code.inchikey,
                "medicine": code.key,
                "eligible": min(a, b) >= 3,
            },
            rows,
        )


def report(t, matrix, ax, sets):
    specs = list(register(t))
    jobs = pd.DataFrame([v for v, _ in specs])
    if len(jobs[jobs.eligible & jobs.previous & jobs.comparison.eq("common")]) != 8:
        raise ValueError("Missing ranked drug")
    measured = []
    expected = []
    for pl in sorted(t.plate.unique()):
        vehicle = t.index[t.plate.eq(pl) & t.drug.eq("dmso")].sort_values()
        n = len(vehicle)
        if n < 6:
            raise ValueError("Too few vehicle wells")
        for name, mask in sets.items():
            x = matrix.to_numpy()[:, mask]
            a = ax[mask]
            controls = make(x[t.index.get_indexer(vehicle)], a)
            cache = {}
            for h, (i, j) in specs:
                if h["plate"] != pl or not h["eligible"]:
                    continue
                ids = i.append([j, vehicle])
                if not ids.is_unique:
                    raise ValueError("Reused well")
                state = make(x[t.index.get_indexer(ids)], a)
                e = np.eye(len(ids))[None, :, :]
                n1, n2 = len(i), len(j)
                drug1 = e[:, :n1]
                drug2 = e[:, n1 : n1 + n2]
                rest = e[:, n1 + n2 :]
                for key, b, c in [
                    ("shared", rest, rest),
                    ("split", rest[:, : n // 2], rest[:, n // 2 :]),
                ]:
                    values = paired(state, drug1, drug2, b, c)
                    for idx, method in enumerate(p.SOURCES):
                        measured.append(
                            {
                                **h,
                                "panel": name,
                                "genes": int(mask.sum()),
                                "method": method,
                                "controls": key,
                                "vehicle_low": b.shape[1],
                                "vehicle_high": c.shape[1],
                                **{k: r[0, idx] for k, r in values.items()},
                            }
                        )
                if (n1, n2) in cache:
                    continue
                cache[n1, n2] = True
                null = vehicle_null(controls, n1, n2)
                for idx, method in enumerate(p.SOURCES):
                    expected.append(
                        dict(
                            plate=pl,
                            panel=name,
                            method=method,
                            low_n=n1,
                            high_n=n2,
                            available=n,
                            draws=0 if null is None else len(null["both"]),
                            **{
                                k: np.nan if null is None else null[k][:, idx].mean()
                                for k in ["same_sign", "both", "every"]
                            },
                        )
                    )
    return jobs, pd.DataFrame(measured), pd.DataFrame(expected)


def summarize(results, expected):
    t = results[results.comparison.eq("common")]
    rows = []
    for (panel, method), group in t.groupby(["panel", "method"]):
        for scope in ["all", "ranked"]:
            v = group if scope == "all" else group[group.previous]
            a = v[v.controls.eq("shared")]
            b = v[v.controls.eq("split")]
            c = a.merge(
                expected,
                on=["plate", "panel", "method", "low_n", "high_n"],
                validate="m:1",
                suffixes=["", "_null"],
            )
            if len(c) != len(a) or len(a) != len(b):
                raise ValueError("Wrong control match")
            y = c[c.draws.gt(0)]
            for key in ("same_sign", "both", "every"):
                rows.append(
                    {
                        "panel": panel,
                        "method": method,
                        "scope": scope,
                        "metric": key,
                        "genes": int(a.genes.iloc[0]),
                        "labels": a.drug.nunique(),
                        "pairs": len(c),
                        "shared": int(c[key].sum()),
                        "split": int(b[key].sum()),
                        "usable": len(y),
                        "observed": y[key].mean(),
                        "vehicle": y[key + "_null"].mean(),
                        "expected_count": y[key + "_null"].sum(),
                    }
                )
    return pd.DataFrame(rows)


def run(counts, dictionary, check=False):
    jobs, results, expected = report(*load(counts, dictionary))
    summary = summarize(results, expected)
    for desc, t in [
        ("pairs", jobs),
        ("doses", results),
        ("vehicle", expected),
        ("summary", summary),
    ]:
        p.publish(p.FOLDER / ("neural_" + desc + ".csv"), t, check)
    print(
        summary[summary.method.eq("generated") & summary.panel.eq("all")].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    run(a.counts, a.dictionary, a.check)
