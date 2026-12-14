"""Predict two reserved clinical protein interactions from tool compounds."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import solve
from scipy.sparse.csgraph import connected_components

from kin_data import FAMILY, HERE, KNOWN, LIMITS, matrices

SEED = 2601212
RULES = ["positive", "three", "structure", "lck", "family", "profile", "mixed"]
NESTED = [0.25, 0.5, 0.75]
CUTOFF = 0.60


def similarity(smiles):
    factory = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    fp = [factory.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    result = np.array([DataStructs.BulkTanimotoSimilarity(x, fp) for x in fp])
    assert np.allclose(result.T, result) and np.allclose(np.diag(result), 1)
    return result


def rank(scores):
    """Rows already sorted on the 14-character key."""
    return np.argsort(-np.asarray(scores), kind="stable")


def ridge(kernel, pred, y):
    mean = y.mean(axis=0)
    coeff = solve(kernel + np.eye(len(kernel)), y - mean, assume_a="pos")
    return pred @ coeff + mean


class Fit:
    def __init__(self, folder):
        self.train, x, y, self.test, z, self.audit = matrices(folder)
        assert not (set(x.columns) & set(LIMITS))
        assert x.columns.equals(z.columns) and list(y.columns) == list(LIMITS)
        assert x.index.is_monotonic_increasing and z.index.is_monotonic_increasing
        self.y = y.to_numpy()
        self.lck = z.LCK.to_numpy()
        self.family = z[FAMILY].max(axis=1).to_numpy()
        self.cut = np.log10(3000 / np.array(list(LIMITS.values())))
        self.n = len(x)
        self.features = x.columns
        smiles = pd.concat([self.train, self.test]).parent
        self.tc = similarity(smiles)
        profile = pd.concat([x, z]).to_numpy()
        self.product = profile @ profile.T
        self.clusters = connected_components(
            self.tc[self.n :, self.n :] >= CUTOFF, directed=False
        )[1]
        self.known = self.test.name.isin(KNOWN).to_numpy()
        self.test = self.test.assign(
            cluster=self.clusters,
            nearest_tool=self.tc[self.n :, : self.n].max(axis=1),
            inputs=(z > 0).sum(axis=1),
        )

    def run(self, idx):
        idx = np.sort(idx)
        n = self.n
        assert idx.min() >= 0 and idx.max() < n and len(set(idx)) == len(idx)
        labels = self.y[idx]
        pos = labels >= self.cut
        s = self.tc[np.ix_(idx, idx)]
        t = self.tc[n:, idx]
        scale = np.diag(self.product)[idx].mean()
        assert scale > 0
        a = self.product[np.ix_(idx, idx)] / scale
        b = self.product[n:, idx] / scale
        three = np.argsort(-t, axis=1, kind="stable")[:, :3]
        common = {
            "three": labels[three].mean(axis=1),
            "structure": ridge(s, t, labels),
            "profile": ridge(a, b, labels),
            "mixed": ridge((a + s) / 2, (b + t) / 2, labels),
        }
        for j, target in enumerate(LIMITS):
            scores = pd.DataFrame(
                {
                    "positive": t[:, pos[:, j]].max(axis=1, initial=0.0),
                    "lck": self.lck,
                    "family": self.family,
                    **{k: v[:, j] for k, v in common.items()},
                },
                index=self.test.index,
            )[RULES]
            assert np.isfinite(scores).all().all()
            yield target, scores.round(11), int(pos[:, j].sum())

    def folds(self):
        for seed in range(SEED, SEED + 10):
            order = np.random.default_rng(seed).permutation(self.n)
            for fraction in NESTED:
                idx = order[: math.ceil(fraction * self.n)]
                for target, scores, hits in self.run(idx):
                    yield target, scores, hits, fraction, len(idx), seed


def top(test, target, scores):
    for subset, mask in [
        ("all", np.ones(len(test), dtype=bool)),
        ("other", ~test.name.isin(KNOWN).to_numpy()),
    ]:
        for method in RULES:
            ranking = rank(scores[method])
            chosen = ranking[mask[ranking]][:5]
            yield {
                "target": target,
                "subset": subset,
                "method": method,
                **{f"rank{i}": test.name.iloc[j] for i, j in enumerate(chosen, 1)},
            }


def verify(name, table, write):
    text = table.to_csv(index=False, float_format="%.11f", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError(f"Result changed in {name}")


def predict(fit, write=False):
    score_tabs, first, smaller = [], [], []
    for target, scores, hits in fit.run(np.arange(fit.n)):
        score_tabs.append(
            fit.test.drop(columns="parent")
            .join(scores)
            .assign(target=target)
            .reset_index()
        )
        first.extend(top(fit.test, target, scores))
        print(f"{target} training hits {hits}/{fit.n}")
    for target, scores, hits, fraction, n, seed in fit.folds():
        digest = hashlib.sha256(
            scores.to_csv(float_format="%.11f").encode()
        ).hexdigest()
        smaller.append(
            {
                "target": target,
                "seed": seed,
                "fraction": fraction,
                "train": n,
                "training_hits": hits,
                "predictions_sha256": digest,
            }
        )
    print(
        f"{len(fit.test)} clinical compounds, {len(set(fit.clusters))} clusters, {len(fit.features)} inputs"
    )
    verify("training_audit.csv", fit.audit, write)
    verify("shared.csv", pd.DataFrame({"feature": fit.features}), write)
    verify("forecasts.csv", pd.concat(score_tabs, ignore_index=True), write)
    verify("picks.csv", pd.DataFrame(first), write)
    verify("subsets.csv", pd.DataFrame(smaller), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    predict(Fit(args.folder), args.write)
