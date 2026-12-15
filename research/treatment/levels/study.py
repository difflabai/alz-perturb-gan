"""Compare the registered concentrations across repeats and independent sources."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models import ARCHIVE, HERE
from prepare import nearest, packed

from measurements import opposition, standard  # isort: skip


def table(path):
    return pd.read_csv(
        path, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def lincs(reach, bridge):
    """Bring in individual gene changes from the original matched lung experiment."""
    records = table(reach / "signatures.csv.gz")
    with np.load(bridge / "reach-expression.npz") as f:
        np.testing.assert_array_equal(f["ids"], records.sig_id)
        x = f["values"]
        if (
            hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()
            != "ead493d8f456eb05d923918c282971f8c9cb26545e66b8aa1ba3b4371b809337"
        ):
            raise ValueError("Wrong source measurements")
        values = pd.DataFrame(x.astype(float), columns=f["genes"])
    take = (records.study == "copd") & records.key.isin(table(HERE / "plan.csv").key)
    m = records[take]
    y = values[take].groupby([m.key, m.pert_dose]).mean().reset_index()
    return packed(y)


def directions(d):
    v = table(HERE.parent / "mechanisms/direction.csv").set_index("gene").direct
    # Exact matched genes and a finite project direction are required.
    return v.loc[d].dropna()


def profiles():
    counts = table(HERE / "counts.csv.gz").set_index("group")
    meta = table(HERE / "plates.csv").set_index("group")
    g = table(HERE / "genes.csv")
    np.testing.assert_array_equal(g.gene_symbol, counts.columns[1:])
    np.testing.assert_array_equal(counts.index, meta.index)
    if not (counts.human_total >= counts.iloc[:, 1:].sum(1)).all():
        raise ValueError("Library size")
    v = directions(g.gene_symbol)
    raw = counts[v.index].to_numpy()
    cpm = 1e6 * raw / counts.human_total.to_numpy()[:, None]
    log = np.log2(1 + cpm)
    ctrl = meta.vehicle.to_numpy()
    if not meta.key.iloc[ctrl].eq("control").all():
        raise ValueError("Vehicle")
    for col in ("plate", "cell_line", "replicate"):
        np.testing.assert_array_equal(meta[col], meta[col].iloc[ctrl])
    t = meta[meta.key != "control"].copy()
    t["control_cells"] = meta.cells.loc[t.vehicle].to_numpy()
    t = t[(t.cells >= 20) & (t.control_cells >= 20)]
    col = ["key", "cell_line", "level"]
    t = t[t.groupby(col).replicate.transform("nunique") == 2].sort_values(
        col + ["replicate"]
    )
    if t.duplicated([*col, "replicate"]).any():
        raise ValueError("Multiple plates")
    contrast = log[t.index] - log[t.vehicle]
    t["score"] = opposition(contrast, v.to_numpy())
    if not np.isfinite(t.score).all():
        raise ValueError("Missing contrast")
    t["line"] = t.cell_line
    return t.reset_index(), contrast, v


def correlation(x, y):
    return float(spearmanr(x, y).statistic) if len(x) > 1 else None


def compare(t, y, v, study):
    panel = table(HERE / "plan.csv").set_index(["key", "line"])
    old = {}
    old_scores = {}
    if study == "copd":
        src = table(HERE / "reference.csv.gz")
        values = src[v.index].to_numpy()
        prior = opposition(values, v.to_numpy())
        orig = table(ARCHIVE / "concentrations.csv").set_index(["key", "pert_dose"])
        for i, (k, x) in enumerate(zip(src.key, src.pert_dose)):
            if abs(orig.at[(k, x), "score"] - prior[i]) > 1e-10:
                raise ValueError("Old scores")
            old.setdefault(k, []).append((x, i))
            old_scores[i] = (x, prior[i], values[i])
    result = []
    for (k, line, x), df in t.groupby(["key", "line", "level"]):
        assert list(df.replicate) == ["rep1", "rep2"]
        a, b = df.index
        u = panel.loc[(k, line)]
        entry = {
            "key": k,
            "name": u["name"],
            "line": line,
            "level": x,
            "plate1": df.plate.iloc[0],
            "plate2": df.plate.iloc[1],
            "cells1": df.cells.iloc[0],
            "cells2": df.cells.iloc[1],
            "control1": df.control_cells.iloc[0],
            "control2": df.control_cells.iloc[1],
            "score1": df.score.iloc[0],
            "score2": df.score.iloc[1],
            "r_genes": correlation(y[a], y[b]),
            "sign_agree": (df.score > 0).nunique() == 1,
        }
        if line == "A549" and (i := nearest(old.get(k), x)) is not None:
            z, score, vec = old_scores[i]
            entry.update(
                {
                    "prior_level": z,
                    "prior_score": score,
                    "r_prior_genes1": correlation(y[a], vec),
                    "r_prior_genes2": correlation(y[b], vec),
                }
            )
        result.append(entry)
    return pd.DataFrame(result)


def pairs(t, y, v):
    p = table(HERE / "plan.csv")
    rows = []
    rng = np.random.default_rng(1512)
    null = np.stack([rng.permutation(v.to_numpy()) for i in range(2000)])
    perm = -(standard(y) @ standard(null).T)
    for a in p[p.lower.notna()].itertuples():
        selected = t[
            (t.key == a.key) & (t.line == a.line) & t.level.isin([a.upper, a.lower])
        ]
        assert len(selected) == 4
        n = int((selected.score > 0).sum())
        rows.append(
            {
                "key": a.key,
                "name": a.name,
                "line": a.line,
                "new_pair": a.new_pair,
                "higher": a.upper,
                "lower": a.lower,
                "positive_of_four": n,
                "min_score": selected.score.min(),
                "max_score": selected.score.max(),
                "fraction_permuted_all_positive": np.mean(
                    (perm[selected.index] > 0).all(0)
                ),
                "fraction_permuted_all_negative": np.mean(
                    (perm[selected.index] < 0).all(0)
                ),
            }
        )
    return pd.DataFrame(rows)


def summary(d, p, study, genes):
    result = {"genes": genes}
    for line, g in d.groupby("line"):
        b = p[p.line == line] if len(p) else p
        new = b[b.new_pair] if len(b) else b
        item = {
            "medicines": g.key.nunique(),
            "conditions": len(g),
            "both_positive": int(((g.score1 > 0) & (g.score2 > 0)).sum()),
            "both_negative": int(((g.score1 < 0) & (g.score2 < 0)).sum()),
            "mixed": int((~g.sign_agree).sum()),
            "score_r": correlation(g.score1, g.score2),
            "median_genes_r": g.r_genes.median(),
            "eligible_pairs": len(b),
            "new_pairs": len(new),
            "four_positive": int((new.positive_of_four == 4).sum()) if len(new) else 0,
        }
        if line == "A549" and study == "copd":
            matched = g[g.prior_level.notna()]
            item["lincs"] = {
                "conditions": len(matched),
                "medicines": matched.key.nunique(),
                "both_agree": int(
                    ((matched.score1 > 0) == (matched.prior_score > 0))[
                        matched.sign_agree
                    ].sum()
                ),
            }
            for j in ("1", "2"):
                item["lincs"][j] = {
                    "score_r": correlation(matched.prior_score, matched["score" + j]),
                    "median_genes_r": matched["r_prior_genes" + j].median(),
                    "sign_agree": int(
                        ((matched["score" + j] > 0) == (matched.prior_score > 0)).sum()
                    ),
                }
        result[line] = item
    return result


def run():
    study = json.loads((HERE / "freeze.json").read_text())["study"]
    t, y, v = profiles()
    d = compare(t, y, v, study)
    p = pairs(t, y, v)
    result = summary(d, p, study, len(v))
    return {
        "replicates.csv": d.to_csv(index=False, float_format="%.12g").encode(),
        "pairs.csv": p.to_csv(index=False, float_format="%.12g").encode(),
        "study.json": (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, nargs=2, metavar=("REACH", "BRIDGE"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.extract:
        if json.loads((HERE / "freeze.json").read_text())["study"] != "copd":
            raise ValueError("Only A549 matches")
        (HERE / "reference.csv.gz").write_bytes(lincs(*args.extract))
    for name, raw in run().items():
        path = HERE / name
        if args.check:
            if path.read_bytes() != raw:
                raise ValueError(path)
        else:
            path.write_bytes(raw)
    print((HERE / "study.json").read_text())
