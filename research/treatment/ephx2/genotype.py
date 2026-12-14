"""Test locked class predictions on the Fig. 4i neuronal genetic comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import HERE, publish
from mouse import book, table
from ranking import panel, report


def measured(frame):
    genes = frame.gene_symbol
    value = pd.to_numeric(frame.log2FoldChange, errors="coerce")
    use = genes.notna() & genes.ne("") & np.isfinite(value)
    return value[use].groupby(genes[use]).mean()


def alignment(rows, ref):
    assert rows.index.is_unique and ref.index.is_unique
    genes = rows.index.intersection(ref.index)
    a = rows.loc[genes].values
    b = ref.loc[genes].values
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b)
    assert len(genes) > 0 and np.all(np.isfinite(denom)) and (denom > 0).all()
    return pd.Series((a.T @ b) / denom, index=rows.columns), len(genes)


def compare(drugs, change, vectors):
    names = panel().index
    assert len(drugs.columns) == 3 * len(names)
    matches, disease, detailed = {}, [], []
    for fold in ("fold0", "fold1", "fold2"):
        d = drugs.filter(regex=f"^{fold}_").rename(
            columns=lambda s, prefix=fold: s.removeprefix(prefix + "_")
        )
        assert set(d.columns) == set(names)
        matches[fold], n = alignment(d, change)
        for name in names:
            detailed.append(
                {
                    "profile": fold,
                    "name": name,
                    "genes": n,
                    "score": matches[fold].loc[name],
                }
            )
        # Held-out genotype is the numerator in every test. A positive
        # disease-alignment score means agreement with control minus AD.
        for label, direction in vectors(
            "neuron", HERE.parent / "current_v17", fold
        ).items():
            series = (-direction).to_frame("health")
            score, count = alignment(series, change)
            disease.append(
                {
                    "profile": fold,
                    "rule": label,
                    "genes": count,
                    "toward_control": score.item(),
                }
            )
    return pd.DataFrame(matches), pd.DataFrame(detailed), pd.DataFrame(disease)


def main(src, long, write):
    from inference import vectors

    b = book(src, 6)
    try:
        raw = table(b, "Fig4i")
    finally:
        b.close()
    change = measured(raw)
    assert len(change) == len(raw) == 16224
    dest = HERE / "extended" if long else HERE
    prefix = "extended/" if long else ""
    drugs = pd.read_csv(dest / "neurons.csv.gz", index_col="gene")
    scores, respond, disease = compare(drugs, change, vectors)
    baselines = pd.DataFrame(
        [
            {
                "rows": len(raw),
                "finite_symbols": len(change),
                "drug_symbols": len(drugs),
                "common": len(drugs.index.intersection(change.index)),
                "EPHX2_rna_log2": change.loc["EPHX2"],
            }
        ]
    )
    publish("allele_data", baselines, write and not long)
    publish("allele_disease", disease, write and not long)
    publish(prefix + "allele_matches", respond, write)
    print(baselines.to_string(index=False))
    print(disease.round(5).to_string(index=False))
    print(scores.round(5).to_string())
    report(dest, write, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--long", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.folder, args.long, args.write)
