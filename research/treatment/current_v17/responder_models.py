"""Limit what an arm mean can identify and predict proportions with simple models."""

import math

import numpy as np
from scipy.special import ndtr

from outside_search import STUDY


def limits(x, study=STUDY):
    """Sharp closures for population shares, ignoring rounding and finite denominators."""
    if not math.isfinite(x):
        raise ValueError("Need finite mean")
    if study == "osteo":
        # Without a plausible finite maximum gain the upper bound is trivial for a positive mean.
        if x < -100:
            raise ValueError("Impossible scan change")
        return 0.0, min(100.0, 100 + x)
    if study == "copd":
        low, high, bad, good = -100, 100, 4, 4
    elif study == "alz":
        low, high, bad, good = -3, 3, 0, 1
    else:
        raise ValueError("Unknown scale")
    if not low <= x <= high:
        raise ValueError("Impossible mean")
    return max(0, 100 * (x - bad) / (high - bad)), min(
        100, 100 * (x - low) / (good - low)
    )


def entropy(x):
    """Seven-category probability of improvement given the mean and no other moments."""
    if not -3 <= x <= 3:
        raise ValueError("Mean outside categories")
    if x == -3:
        return 0.0
    if x == 3:
        return 100.0
    k = np.arange(-3, 4)
    left, right = -48.0, 48.0
    for _ in range(80):
        v = (left + right) / 2
        weights = np.exp(v * k)
        p = weights / weights.sum()
        if p @ k < x:
            left = v
        else:
            right = v
    if abs(p @ k - x) > 1e-10:
        raise ArithmeticError("Mean constraint failed")
    return 100 * p[4:].sum()


def project(means, sd, study=STUDY):
    threshold = {"copd": 4.0, "osteo": 0.0, "alz": 0.5}[study]
    return 100 * ndtr((means - threshold) / sd)


def choose_sd(train, study=STUDY):
    size = {
        "copd": np.arange(1.0, 51.0),
        "osteo": np.arange(1.0, 41.0) / 2,
        "alz": np.arange(1.0, 31.0) / 10,
    }[study]
    vals = train[["left_mean", "right_mean"]].to_numpy(dtype=float)
    obs = train[["left_pct", "right_pct"]].to_numpy(dtype=float)
    if train.key.nunique() < 3 or not np.isfinite(obs).all():
        raise ValueError("Check groups")
    w = 1 / train.groupby("key").key.transform("size").to_numpy()
    scores = np.abs(project(vals[:, :, None], size, study) - obs[:, :, None]).mean(
        axis=1
    )
    cost = (w / w.sum()) @ scores
    return size[int(cost.argmin())]


def other_models(panel, study=STUDY):
    # This function takes no target proportions from the test group.
    groups = []
    for k in sorted(panel.key.unique()):
        train = panel.loc[panel.key != k]
        q = panel.loc[panel.key == k, ["trial", "left_mean", "right_mean"]].copy()
        sd = choose_sd(train, study)
        if set(train.trial) & set(q.trial):
            raise ValueError("Overlapping trials")
        q["spread"] = sd
        for name in ("left", "right"):
            x = q[name + "_mean"]
            q[name + "_normal"] = project(x, sd, study)
            v = [limits(p, study) for p in x]
            q[name + "_min"] = [a for a, b in v]
            q[name + "_max"] = [b for a, b in v]
            if study == "alz":
                q[name + "_entropy"] = x.map(entropy)
        q["normal"] = q.left_normal - q.right_normal
        if study == "alz":
            q["entropy"] = q.left_entropy - q.right_entropy
        q["loose_min"] = q.left_min - q.right_max
        q["loose_max"] = q.left_max - q.right_min
        groups.append(q.drop(columns=["left_mean", "right_mean"]))
    return groups
