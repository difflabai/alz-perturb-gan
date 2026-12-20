"""Fit and compare one set of controllers on grouped out-of-sample scores."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve

FRACTIONS = (0.25, 0.5, 1.0)
SEEDS = (22, 251)
SEED = 20122026
ARM = "v21-linear"
N = 5
CHEM = ["Chemistry neighbors", "Chemistry ridge"]
LAB = [
    "Image change",
    "Image agreement",
    "Image ridge",
    "RNA ridge",
    "Count at 3.33",
    "Count at 10",
]
CELL = [
    f"CellGemma {s} {k}"
    for s in ["reference", "measured", "projected", "generated"]
    for k in ["length", "ridge"]
]
FEATURES = CHEM + LAB + CELL
MAIN = "ParticleGAN"
SEPARATE = [f"ParticleGAN {seed}" for seed in SEEDS]
NULLS = ["Random order", "Shuffled training"]
MEAN = "Average of 16"
FITTED = "All inputs ridge"
MEASURED = "Average of 6 lab scores"
NAMES = [
    MAIN,
    *SEPARATE,
    MEAN,
    MEASURED,
    FITTED,
    "Chemistry only",
    "Lab and chemistry",
    "No generated profile",
    "Simulated and chemistry",
    "Availability only",
    "Original best",
    "Example mean",
    "Random search",
    "Local search",
    *NULLS,
    *FEATURES,
]


def unit(v):
    return v / max(np.linalg.norm(v), 1.0e-12)


def neighbors(scores, k=3):
    k = min(k, scores.shape[1])
    if k == 0:
        raise ValueError("No chemical examples")
    edge = np.partition(scores, -k, axis=1)[:, [-k]]
    first = scores > edge
    tied = scores == edge
    return (
        first + tied * ((k - first.sum(1, keepdims=True)) / tied.sum(1, keepdims=True))
    ) / k


def midrank(ref, values):
    """Missing features and a constant tied score are neutral."""
    out = np.zeros_like(values, float)
    for j, v in enumerate(ref.T):
        a = np.sort(v[np.isfinite(v)])
        if not len(a):
            continue
        keep = np.isfinite(values[:, j])
        b = values[keep, j]
        out[keep, j] = (
            np.searchsorted(a, b, "left") + np.searchsorted(a, b, "right")
        ) / len(a) - 1
    return out


def linear(x, y, z):
    u = x.mean(axis=0)
    g = x - u
    return y.mean() + (z - u) @ solve(
        g.T @ g + np.eye(g.shape[1]), g.T @ (y - y.mean()), assume_a="pos"
    )


def ridge(k, train, y, query):
    """Exclude missing rows and center using only training observations."""
    if len(train) != len(y) or not np.isfinite(y).all():
        raise ValueError("Unlabeled training row")
    ok = np.diag(k) > 0
    take = ok[train]
    keep = ok[query]
    out = np.full(len(query), np.nan)
    if not np.any(take) or not np.any(keep):
        return out
    a = train[take]
    b = y[take]
    fit = solve(k[np.ix_(a, a)] + np.eye(len(a)), b - b.mean(), assume_a="pos")
    out[keep] = b.mean() + k[np.ix_(query[keep], a)] @ fit
    return out


@dataclass
class Study:
    family: np.ndarray
    group: np.ndarray
    order: np.ndarray
    static: np.ndarray
    kernels: dict
    observed: np.ndarray

    def validate(self):
        n = len(self.family)
        if self.static.shape != (n, 16) or self.observed.shape != (n, 4):
            raise ValueError("Incomplete inputs")
        if set(self.kernels.keys()) != {1, 4, 5, 9, 11, 13, 15} or any(
            x.shape != (n, n) or not np.isfinite(x).all() for x in self.kernels.values()
        ):
            raise ValueError("Kernel inputs")
        if not np.isfinite(self.static[:, [8, 10, 12, 14]]).all():
            raise ValueError("Incomplete model states")
        if not np.isin(self.observed, [0, 1]).all() or not np.all(
            np.diag(self.kernels[1]) > 0
        ):
            raise ValueError("Coverage error")
        if (
            np.unique(self.group).size != 4
            or len(set(zip(self.family, self.group, self.order, strict=True)))
            != len(set(self.family))
            or len(set(self.order)) != len(set(self.family))
        ):
            raise ValueError("Families not separated")

    def split(self, fold, fraction):
        train = np.zeros(len(self.family), bool)
        test = self.group == fold
        for group in np.unique(self.group[~test]):
            eligible = self.group == group
            order = np.unique(self.order[eligible])
            train |= eligible & (
                self.order <= order[int(np.ceil(len(order) * fraction)) - 1]
            )
        if (
            (train & test).any()
            or not test.any()
            or not train.any()
            or set(self.family[train]) & set(self.family[test])
        ):
            raise ValueError("Contaminated split")
        return np.flatnonzero(train), np.flatnonzero(test)

    def raw(self, train, y, query):
        if set(self.family[train]) & set(self.family[query]):
            raise ValueError("Family seen in fit")
        s = self.static[query].copy()
        s[:, 0] = neighbors(self.kernels[1][np.ix_(query, train)]) @ y
        for j, block in self.kernels.items():
            s[:, j] = ridge(block, train, y, query)
        return s

    def data(self, train, y, test):
        inner = np.full((len(train), 16), np.nan)
        group = self.group[train]
        for k in np.unique(group):
            sel = group == k
            inner[sel] = self.raw(train[~sel], y[~sel], train[sel])
        outer = self.raw(train, y, test)
        return midrank(inner, inner), midrank(inner, outer)


def pairs(group, family, y):
    left = np.flatnonzero(y == 1)
    right = np.flatnonzero(y == 0)
    i, j = np.where(
        (group[left, None] == group[right]) & (family[left, None] != family[right])
    )
    return left[i], right[j]


def quality(scores, ab):
    a, b = ab
    if not len(a):
        return np.full(scores.shape[1], 0.5)
    delta = scores[a] - scores[b]
    return ((delta > 0) + 0.5 * (delta == 0)).mean(0)


def preference(choices, x, ab):
    q = quality(x @ choices.T, ab)
    i = int(np.argmax(q))
    return unit(choices[i]), i, float(q[i])


def search(x, ab, fit):
    """Tune on training pairs only. Record every PG draw and chosen index."""
    rng = np.random.default_rng(SEED)
    w = rng.uniform(-1, 1, (64, 16))
    score = quality(x @ w.T, ab)
    best = np.argsort(-score, kind="stable")[:24]
    examples = w[best]
    extra = {
        "pairs": len(ab[0]),
        "selected": best.tolist(),
        "original": score.tolist(),
        "runs": [],
    }
    prefs = {
        "Original best": unit(examples[0]),
        "Example mean": unit(examples.mean(axis=0)),
    }
    searches = {k: [] for k in ("Random search", "Local search", MAIN)}
    for seed, name in zip(SEEDS, SEPARATE, strict=True):
        gen = np.random.default_rng(seed)
        random = gen.uniform(-1, 1, (24, 16))
        local = (
            examples[gen.integers(0, len(examples), 24)] + gen.normal(0, 0.1, (24, 16))
        ).clip(-1, 1)
        if not len(ab[0]):
            report = {"status": "no pairs", "steps": [], "seed": seed}
            generated = np.ones_like(examples)
        else:
            report = fit(examples, seed, ARM)
            if report["status"] != "completed" or report["steps"][-1]["step"] != 1200:
                # No replacement model. The pooled rule is missing if either seed fails.
                generated = None
            else:
                generated = np.clip(np.asarray(report["steps"][-1]["raw"]), -1, 1)
                if generated.shape != (24, 16) or not np.isfinite(generated).all():
                    raise ValueError("Missing draw")
        report["choices"] = {}
        for method, bank in zip(searches, [random, local, generated], strict=True):
            if bank is None:
                vector = np.full(16, np.nan)
            elif not len(ab[0]):
                vector = unit(np.ones(16))
            else:
                vector, i, q = preference(bank, x, ab)
                report["choices"][method] = {"index": i, "training": q}
            searches[method].append(vector)
        extra["runs"].append(report)
        prefs[name] = searches[MAIN][-1]
    for method, w in searches.items():
        prefs[method] = np.mean(w, axis=0)
    if not len(ab[0]):
        prefs = {k: unit(np.ones(16)) for k in prefs}
    return prefs, extra


def predict(study, train, labels, test, fit):
    """Only labels for train enter this interface. Never read an outer result."""
    y = np.asarray(labels, float)
    if len(y) != len(train) or not np.isin(y, [0, 1]).all():
        raise ValueError("Wrong training labels")
    x, z = study.data(train, y, test)
    group = study.group[train]
    ab = pairs(group, study.family[train], y)
    prefs, audit = search(x, ab, fit)
    scores = {k: z @ w for k, w in prefs.items()}
    scores.update(zip(FEATURES, z.T, strict=True))
    scores[MEAN] = z.mean(axis=1)
    scores[MEASURED] = z[:, 2:8].mean(axis=1)
    for name, idx in [
        (FITTED, slice(None)),
        ("Chemistry only", slice(2)),
        ("Lab and chemistry", slice(8)),
        ("No generated profile", slice(14)),
        ("Simulated and chemistry", [0, 1, *range(8, 16)]),
    ]:
        scores[name] = linear(x[:, idx], y, z[:, idx])
    scores["Availability only"] = linear(study.observed[train], y, study.observed[test])
    scores[NULLS[0]] = np.random.default_rng(SEED + 1).uniform(
        -1, 1, len(study.family)
    )[test]
    gen = np.random.default_rng(SEED + 2)
    null = y.copy()
    for k in np.unique(group):
        mask = group == k
        null[mask] = gen.permutation(y[mask])
    sx, sz = study.data(train, null, test)
    scores[NULLS[1]] = linear(sx, null, sz)
    if set(scores) != set(NAMES):
        raise ValueError("Missing prediction")
    for k, v in scores.items():
        if not np.isfinite(v).all() and not (
            k in [MAIN, *SEPARATE] and np.isnan(v).all()
        ):
            raise ValueError("Non-finite scores")
    return {k: scores[k] for k in NAMES}, prefs, audit
