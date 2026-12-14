"""Forecast score directions on unseen identifier blocks in the released ITT set."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from endpoints import FEATURES, cli, joint, read, save, verify

TWO = ["ADAScog", "ADCSADL"]
SETS = {
    "mri": ["Group"],
    "two_scores": TWO,
    "severity": TWO + ["Age", "Education level", "KMMSE", "CDRSB"],
    "all": FEATURES,
}
BASIC = ["fraction", "mri", "two_scores", "severity"]
SEED = 20412


def split(block, count):
    """Use a fixed nested permutation of whole training blocks for each test set."""
    groups = np.unique(block)
    for i, g in enumerate(groups):
        train = np.random.default_rng(SEED + i).permutation(groups[groups != g])[:count]
        yield (
            np.flatnonzero(np.isin(block, train)),
            np.flatnonzero(block == g),
            SEED + i,
        )


def fit(x, block, count, trees=300):
    y = joint(x).to_numpy(dtype=float)
    delta = x[[k + "_B" for k in TWO]].to_numpy(float)
    values = x[FEATURES].to_numpy(float)
    p = {k: np.full(len(y), np.nan) for k in ["fraction", *SETS, "forest"]}
    changes = {
        k: np.full(delta.shape, np.nan) for k in ["zero", "mean", "two_scores", "all"]
    }
    sizes = []
    for train, test, seed in split(block, count):
        sizes.append(len(train))
        target = y[train]
        p["fraction"][test] = target.mean()
        changes["zero"][test] = 0
        changes["mean"][test] = delta[train].mean(axis=0)
        for key, names in SETS.items():
            v = values[:, [FEATURES.index(k) for k in names]]
            scale = StandardScaler().fit(v[train])
            u = scale.transform(v[train])
            z = scale.transform(v[test])
            model = LogisticRegression(
                C=0.1, solver="lbfgs", max_iter=2000, tol=1e-9
            ).fit(u, target)
            p[key][test] = model.predict_proba(z)[:, 1]
            if key in changes:
                changes[key][test] = Ridge(alpha=10).fit(u, delta[train]).predict(z)
        forest = RandomForestClassifier(
            n_estimators=trees,
            min_samples_leaf=12,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        p["forest"][test] = forest.fit(values[train], target).predict_proba(
            values[test]
        )[:, 1]
    if any(not np.all(np.isfinite(t)) for t in [*p.values(), *changes.values()]):
        raise ValueError("Missing prediction")
    return y, delta, p, changes, np.median(sizes)


def ranking(y, prob, block):
    a, b = y == 1, y == 0
    d = prob[a, None] - prob[b][None, :]
    match = block[a, None] == block[b][None, :]
    wins = (d > 0) + 0.5 * (d == 0)
    return wins, match


def roc(y, p, block, counts):
    wins, match = ranking(y, p, block)
    within = wins[match].mean()
    # Weights for resampling a block. A within-block pair contributes once
    # per sampled copy of its block, a pooled pair once per cross-product.
    pos = counts[:, y == 1]
    neg = counts[:, y == 0]
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    pooled = ((pos @ wins) * neg).sum(axis=1) / denominator
    paired = (pos @ (wins * match).sum(axis=1)) / (pos @ match.sum(axis=1))
    return {
        "auc": roc_auc_score(y, p),
        "within_auc": within,
        "within_pairs": match.sum(),
        "auc_low": np.quantile(pooled, 0.025),
        "auc_high": np.quantile(pooled, 0.975),
        "within_low": np.quantile(paired, 0.025),
        "within_high": np.quantile(paired, 0.975),
    }


def weights(block, draws=10000):
    u, idx = np.unique(block, return_inverse=True)
    sampled = np.random.default_rng(SEED).multinomial(
        len(u), np.full(len(u), 1 / len(u)), size=draws
    )
    return sampled[:, idx].astype(float)


def assess(y, p, block, counts):
    flagged = p < 0.5
    return dict(
        **roc(y, p, block, counts),
        brier=np.mean((p - y) ** 2),
        mean_predicted=p.mean(),
        preserved=y.mean(),
        calibration=p.mean() - y.mean(),
        flagged=flagged.sum(),
        loss_flagged=(1 - y[flagged]).sum(),
        loss_missed=(1 - y[~flagged]).sum(),
        preserved_flagged=y[flagged].sum(),
    )


def run(x):
    verify(x)
    block = pd.factorize(x.SubjectID.str[:2], sort=True)[0]
    counts = weights(block)
    binary = []
    continuous = []
    contrasts = []
    for count in [6, 13, 19]:
        y, delta, p, changes, size = fit(x, block, count)
        design = {"train_blocks": count, "median_train_n": size, "test_n": len(x)}
        for k, prob in p.items():
            binary.append(dict(**design, rule=k, **assess(y, prob, block, counts)))
        for k, pred in changes.items():
            for j, endpoint in enumerate(TWO):
                err = pred[:, j] - delta[:, j]
                continuous.append(
                    dict(
                        **design,
                        endpoint=endpoint,
                        rule=k,
                        rmse=np.sqrt((err**2).mean()),
                        mae=np.abs(err).mean(),
                        bias=err.mean(),
                    )
                )
        if count != 19:
            continue
        for k in ["all", "forest"]:
            for q in BASIC:
                diff = (p[k] - y) ** 2 - (p[q] - y) ** 2
                boot = (counts @ diff) / counts.sum(axis=1)
                contrasts.append(
                    {
                        "model": k,
                        "baseline": q,
                        "difference": diff.mean(),
                        "lower": np.quantile(boot, 0.025),
                        "upper": np.quantile(boot, 0.975),
                    }
                )
    return pd.DataFrame(binary), pd.DataFrame(continuous), pd.DataFrame(contrasts)


def main():
    args = cli()
    work = run(read(args.s1))
    for name, df in zip(["joint", "changes", "paired"], work, strict=True):
        save(name, df, args.write)


if __name__ == "__main__":
    main()
