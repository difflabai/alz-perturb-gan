"""Donor-level measurement and paired uncertainty, independent of GAN training."""

from __future__ import annotations

import numpy as np

from prepare import check, log_counts

N_BOOT = 20000
N_PROBE = 512
SEED = 20261224
MEASURED = ("observed", "pooled")


def group_average(x, group, n=4):
    """The first axis is the unit, never the number of stochastic model draws."""
    check(set(group) == set(range(n)), "A group is missing")
    return np.stack([np.mean(x[group == i], 0, dtype=np.float64) for i in range(n)])


def donor_profiles(data):
    x = log_counts(data["counts"])

    def donor_mean(y):
        return group_average(y, data["donor"], len(data["stage"]))

    return {
        "profile": donor_mean(x),
        "second": donor_mean(x**2),
        "zero": donor_mean(x == 0),
        "mixture": donor_mean(np.eye(6)[data["subtype"]]),
    }


def empirical(data, *, pooled=False):
    """Each donor receives equal weight regardless of cell number."""
    stats = donor_profiles(data)
    if pooled:
        return {
            k: np.repeat(v.mean(0, keepdims=True), 4, axis=0) for k, v in stats.items()
        }
    return {k: group_average(v, data["stage"]) for k, v in stats.items()}


def sample_observed(data, kind):
    rng = np.random.default_rng(SEED)
    by = [np.flatnonzero(data["donor"] == d) for d in range(len(data["stage"]))]
    if kind == "held":
        rows = [rng.choice(idx, min(N_PROBE, len(idx)), replace=False) for idx in by]
    else:
        check(kind in MEASURED, "Unknown reference")
        rows = []
        for s in range(4):
            ids = (
                np.flatnonzero(data["stage"] == s)
                if kind == "observed"
                else np.arange(len(by))
            )
            selected = rng.choice(ids, size=N_PROBE)
            rows.append(np.array([rng.choice(by[d]) for d in selected]))
    return [log_counts(data["counts"][i]) for i in rows]


def distance(a, b, same=False):
    """Mean root mean squared distance across genes, including diagonal."""
    qa = np.einsum("ij,ij->i", a, a)
    qb = np.einsum("ij,ij->i", b, b)
    d = qa[:, None] + qb[None, :] - 2 * (a @ b.T)
    np.maximum(d, 0, out=d)
    if same:
        np.fill_diagonal(d, 0)
    return np.sqrt(d / a.shape[1]).mean(dtype=np.float64)


class Energy:
    def __init__(self, test, scale):
        self.scale = scale
        self.stage = test["stage"]
        self.cells = [a / scale for a in sample_observed(test, "held")]
        self.internal = np.array([distance(a, a, True) for a in self.cells])

    def __call__(self, probe):
        y = [a / self.scale for a in probe]
        intra = [distance(a, a, True) for a in y]
        return (
            np.array(
                [
                    2 * distance(a, y[s]) - intra[s]
                    for a, s in zip(self.cells, self.stage)
                ]
            )
            - self.internal
        )


def block_noise(a, sd):
    blocks = a.get("block_means")
    if blocks is None:
        return np.zeros(4)
    return np.mean(blocks.var(1, ddof=1) / sd**2, axis=1) / blocks.shape[1]


def errors(pred, actual, stage, sd):
    """One value per person. Pool before taking square roots."""

    def std(row):
        return np.sqrt(np.maximum(0, row["second"] - row["profile"] ** 2))

    a, b = pred["profile"][stage], actual["profile"]
    return {
        "mse": np.square((a - b) / sd).mean(1),
        "log_mse": np.square(a - b).mean(1),
        "sd_mse": np.square((std(pred)[stage] - std(actual)) / sd).mean(1),
        "zero_mae": np.abs(pred["zero"][stage] - actual["zero"]).mean(1),
        "subtype_tv": 0.5 * np.abs(pred["mixture"][stage] - actual["mixture"]).sum(1),
        "simulation_mse": block_noise(pred, sd)[stage],
    }


def contrast(profile, sd):
    return (profile[..., 3, :] - profile[..., 0, :]) / sd


def gene_summary(profiles, train, test, sd, genes):
    """Hold gene selection fixed across all seeds, including ties."""
    y = contrast(profiles, sd)
    tr = contrast(train, sd)
    te = contrast(test, sd)
    top = np.argsort(-np.abs(tr), kind="stable")[:100]
    sign = np.sign(y[:, top])
    a, b = np.triu_indices(len(y), 1)
    pos = int(np.flatnonzero(genes == "CLEC5A").item())
    effects = profiles[:, 3, pos] - profiles[:, 0, pos]
    common = {
        "clec5a_training": float(train[3, pos] - train[0, pos]),
        "clec5a_held": float(test[3, pos] - test[0, pos]),
        "clec5a_mean": float(effects.mean()),
        "high_not_ad_rmse": float(np.sqrt(np.mean((y - te) ** 2))),
        "contrast_seed_mse": float(np.mean(y.var(axis=0, ddof=1)))
        if len(y) > 1
        else None,
        "top100_pair_agreement": float((sign[a] == sign[b]).mean()) if len(a) else None,
        "top100_held_agreement": float((sign == np.sign(te[top])).mean()),
        "top100_train_agreement": float((sign == np.sign(tr[top])).mean()),
        "positive": int((effects > 0).sum()),
        "seeds": len(y),
    }
    return common, effects


def summarize(err, stage):
    """Average paired seed errors per donor, then donors per stage."""
    stages = {k: group_average(np.mean(v, axis=0), stage) for k, v in err.items()}
    means = {k: float(a.mean()) for k, a in stages.items()}
    result = {
        "profile_rmse": means["mse"] ** 0.5,
        "mc_adjusted_rmse": max(0, means["mse"] - means["simulation_mse"]) ** 0.5,
        "log_rmse": means["log_mse"] ** 0.5,
        "spread_rmse": means["sd_mse"] ** 0.5,
        "zero_mae": means["zero_mae"],
        "subtype_tv": means["subtype_tv"],
    }
    if "energy" in means:
        result["energy"] = means["energy"]
    for name, x in zip(["not_ad", "low", "intermediate", "high"], stages["mse"]):
        result[name] = float(x**0.5)
    return result


def paired_gain(reference, model, stage, *, n=N_BOOT):
    """Fixed fitted predictions with the same resampled donor positions in both arms."""
    check(
        reference.ndim == model.ndim == 2
        and reference.shape[1] == model.shape[1] == len(stage),
        "Paired donor axis",
    )
    # Number of seeds can differ for a deterministic reference.
    values = np.stack([reference.mean(0), model.mean(0)], 1)
    check(np.isfinite(values).all() and np.min(values) >= 0, "Invalid squared errors")
    groups = group_average(values, stage)

    def pc(pair):
        check(np.all(pair[..., 0] > 0), "Zero reference error")
        return 100 * (1 - np.sqrt(pair[..., 1] / pair[..., 0]))

    gain = float(pc(groups.mean(0)))
    ratio = np.sqrt(groups[:, 1] / groups[:, 0])
    delta = np.sqrt(values[:, 1]) - np.sqrt(values[:, 0])
    result = {
        "gain_pct": gain,
        "worst_stage_ratio": float(ratio.max()),
        "people_improved": int((delta < 0).sum()),
        "donors": len(stage),
        "lo": None,
        "hi": None,
    }
    if np.bincount(stage).min() > 1:
        rng = np.random.default_rng(SEED)
        draws = np.zeros((n, 2), dtype=float)
        for g in range(4):
            idx = np.flatnonzero(stage == g)
            draws += values[rng.choice(idx, size=(n, len(idx)))].mean(1) * 0.25
        low, high = np.quantile(pc(draws), [0.025, 0.975])
        result.update(lo=float(low), hi=float(high))
    return result


def decision(comparisons, genes):
    """Exact gate specified in PROTOCOL.md. No rounded inputs."""
    criteria = {}
    for study in ("original", "cv"):
        primary = comparisons[study, "pca"]
        criteria[f"{study}_5pct_gain"] = primary["gain_pct"] >= 5
        criteria[f"{study}_stages"] = primary["worst_stage_ratio"] <= 1.05
        a, b = [genes[study, k]["contrast_seed_rms"] for k in ("jepa", "pca")]
        criteria[f"{study}_stability"] = a <= 1.05 * b
    criteria["cv_paired_interval"] = comparisons["cv", "pca"]["lo"] > 0
    for name in ("recon", "observed"):
        criteria[f"cv_beats_{name}"] = comparisons["cv", name]["gain_pct"] > 0
    orig = genes["original", "jepa"]
    criteria["original_CLEC5A_positive"] = orig["positive"] == orig["seeds"] == 5
    return {"advance": all(criteria.values()), "criteria": criteria}
