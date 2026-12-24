"""Check direction in separate untreated tissue. Export only aggregate comparisons."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import screen as s
from response import REPS, ROOT, interval, profiles
from simulate import PHASE1, PHASE2


def draw(n, rng):
    p = np.full(n, 1 / n)
    return np.vstack([p, rng.multinomial(n, p, size=REPS) / n])


def contrast(x, labels, sex=None):
    """Control minus disease with stratified, whole-person sampling."""
    if not x.index.is_unique or not x.columns.is_unique or set(labels) != {0, 1}:
        raise ValueError("Repeated or unlabelled observations")
    rng = np.random.default_rng(s.SEED)
    w = np.zeros((REPS + 1, len(labels)))
    strata = (
        [np.ones(len(labels), bool)]
        if sex is None
        else [sex == level for level in ("female", "male")]
    )
    if not np.all(np.sum(strata, axis=0) == 1):
        raise ValueError("Ambiguous strata")
    for label, sign in [(0, 1), (1, -1)]:
        for group in strata:
            use = (labels == label) & group
            if not use.any():
                raise ValueError("Empty group")
            w[:, use] = sign * draw(use.sum(), rng) / len(strata)
    np.testing.assert_allclose(w[:, labels == 1].sum(1), -1)
    np.testing.assert_allclose(w[:, labels == 0].sum(1), 1)
    return s.unit(w @ x.to_numpy())


def cohorts(source, other, genes):
    sys.path.insert(0, str(s.V17))
    if s.STUDY == "alz":
        import shared_data

        x, meta = shared_data.target(source, other)
        if not x.index.equals(meta.index):
            raise ValueError("Donor order")
        for group in ("consensus", "age 80+"):
            q = meta.loc[meta[group]]
            t = x.loc[q.index, genes]
            y = q.label.to_numpy()
            sex = q.sex.to_numpy() if group == "age 80+" else None
            yield (
                "SEA-AD " + group,
                group == "consensus",
                len(q),
                genes,
                contrast(t, y, sex),
            )
    elif s.STUDY == "copd":
        import lung_data as ld

        for platform in ld.EXTERNAL:
            q = ld.cache(other, platform)
            t = pd.DataFrame(q["x"], columns=q["genes"]).loc[:, genes]
            yield "GSE47460 " + platform, True, len(t), genes, contrast(t, q["label"])
    elif s.BONE:
        import formation_eval

        x, donors, ids = formation_eval.external(other)
        labels = s.read(s.V17 / "formation/profile_map.csv.gz")
        keep = (
            labels.shared
            & ~labels.gene.duplicated(keep=False)
            & labels.gene.isin(genes)
        )
        lookup = labels.loc[keep].set_index("target", verify_integrity=True).gene
        use = pd.Index(ids).isin(lookup.index)
        common = pd.Index(lookup.loc[ids[use]])
        if not common.is_unique or len(common) < 0.85 * len(genes):
            raise ValueError("Insufficient shared genes")
        # Keep donors on the first axis despite NumPy's advanced indexing.
        y = (x[-1] - x[0])[:, use]
        if y.shape != (len(donors), len(common)) or len(set(donors)) != len(donors):
            raise ValueError("Unpaired cultures")
        sample = draw(len(y), np.random.default_rng(s.SEED))
        yield "GSE185951", True, len(y), common, s.unit(sample @ y)


def stats(sample):
    lo, hi = interval(sample[1:])
    return {"cosine": sample[0], "lower": lo, "upper": hi}


def evaluate(source, other, check):
    train, panel, _ = s.rows()
    pred, obs = profiles(train, panel)
    genes = pd.Index(s.read(PHASE1 / "genes.csv").gene)
    if len(genes) != s.N_GENES or not genes.is_unique:
        raise ValueError("Training genes changed")
    lists, drugs = [], []
    for cohort, primary, n, keep, reference in cohorts(source, other, genes):
        params = {"cohort": cohort, "primary": primary, "people": n, "genes": len(keep)}
        for folder, data in ((PHASE1, pred["ridge"]), (PHASE2, obs)):
            a = reference @ s.unit(data.loc[panel.index, keep].to_numpy()).T
            for key, col in zip(panel.index, a.T, strict=True):
                drugs.append({**params, "phase": folder.name, "key": key, **stats(col)})
            for scope, budget in s.RUNS.items():
                picks = json.loads((folder / (scope + "_picks.json")).read_text())
                for method, names in picks.items():
                    ix = panel.index.get_indexer(names)
                    if len(set(ix)) != budget or min(ix) < 0:
                        raise ValueError("Selection changed")
                    views = a[:, ix]
                    if method == s.METHODS["nearest"]:
                        views = (
                            reference
                            @ s.unit(pred["nearest"].loc[names, keep].to_numpy()).T
                        )
                    elif method == s.METHODS["reverse"]:
                        views = -views
                    lists.append(
                        {
                            **params,
                            "phase": folder.name,
                            "pool": scope,
                            "method": method,
                            "budget": budget,
                            "pointing_toward": int((views[0] > 0).sum()),
                            **stats(views.mean(axis=1)),
                        }
                    )
    out = pd.DataFrame(lists).round(9)
    s.save(ROOT / "cohorts.csv", out, check)
    s.save(ROOT / "cohort_directions.csv", pd.DataFrame(drugs).round(9), check)
    print(out.query("pool=='screen' & method=='ParticleGAN'").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--other", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    evaluate(args.source, args.other, args.check)
