"""Shared harness for ALZ paper-watch toy tests.

The small conditional ParticleGAN networks run on CPU by default and support
CUDA. The harness uses public trainer recipes, caller-side condition
concatenation, mean-shift and shuffled-condition controls, and distribution
metrics including energy distance and shift-direction cosine.

The GAN formulation is never touched by this harness or by the tests:
conditioning lives entirely in the caller-supplied networks, exactly the
way the production ALZ adapter wraps the trainer.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from particlegan import GANTrainer, get_recipe
from particlegan.init import deterministic_orthogonal_

HIDDEN = 96
Z_DIM = 16
NUM_PARTICLES = 64
BATCH = 64


class _CondGenerator(nn.Module):
    def __init__(self, z_dim: int, n_cond: int, data_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + n_cond, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, data_dim),
        )
        self.register_buffer("cond", torch.zeros(n_cond))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        c = self.cond.unsqueeze(0).expand(z.shape[0], -1)
        return self.net(torch.cat([z, c], dim=1))


class _CondCritic(nn.Module):
    def __init__(self, data_dim: int, n_cond: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim + n_cond, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, 1),
        )
        self.register_buffer("cond", torch.zeros(n_cond))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cond.unsqueeze(0).expand(x.shape[0], -1)
        return self.net(torch.cat([x, c], dim=1))


@dataclass(frozen=True)
class TrainingSettings:
    z_dim: int = Z_DIM
    num_particles: int = NUM_PARTICLES
    batch_size: int = BATCH
    d_lr_mult: float | None = None
    prior_lr_mult: float | None = None
    prior_sigma: float = 0.025
    stratified_prior: bool = False
    optimizer_smoothing: float | None = None
    betas: tuple[float, float] | None = None
    total_steps: int | None = None
    lr_anneal_start: float | None = None
    lr_floor: float | None = None
    network_lr_floor: float | None = None
    prior_reg: float | None = None
    prior_reg_target_std: float | None = None
    reg_coeff: float | None = None
    reg_kappa: float | None = None
    rhbi_eps: float | None = None
    rhbi_iters: int | None = None
    rhbi_rho: float | None = None
    rhbi_tau: float | None = None
    rhbi_relativistic_weight: float | None = None
    rhbi_nn_quantile: float | None = None
    rhbi_self_coupling: str | None = None
    generator_output_init_gain: float = 1.0
    output_noise_std: float | None = None

    def recipe_overrides(self):
        harness_fields = {"prior_sigma", "stratified_prior", "generator_output_init_gain"}
        return {key: value for key, value in asdict(self).items() if value is not None and key not in harness_fields}

    def __post_init__(self):
        if type(self.stratified_prior) is not bool:
            raise ValueError("stratified_prior must be a boolean")
        if not np.isfinite(self.prior_sigma) or self.prior_sigma < 0:
            raise ValueError("prior sigma must be finite and nonnegative")
        if not np.isfinite(self.generator_output_init_gain) or self.generator_output_init_gain <= 0:
            raise ValueError("generator output initialization gain must be finite and positive")


@contextmanager
def seeded_cpu_rng(seed: int):
    """Pair ambient CPU draws (including recipe.make_prior) and restore caller RNG on exit.

    Wrap both construction and fitting of each CPU arm separately with the same seed.
    The trainer seed still controls its own generators.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield


class ConditionalPGAN:
    """One conditional ParticleGAN over (condition -> distribution).

    Conditions are rotated step by step; each step trains on a real batch
    drawn from a single condition, with the condition one-hot fed to both
    networks by the wrappers above.
    """

    def __init__(
        self, data_dim: int, n_cond: int, seed: int = 0, *,
        learning_rate: float | None = None, recipe_name: str = "empf",
        device: str | torch.device = "cpu", use_recipe_defaults: bool = False,
        settings: TrainingSettings | None = None,
    ):
        self.n_cond = n_cond
        self.device = torch.device(device)
        if use_recipe_defaults:
            if learning_rate is not None or settings is not None:
                raise ValueError("explicit training overrides cannot be used with recipe defaults")
            recipe = get_recipe(recipe_name)
        else:
            settings = settings or TrainingSettings()
            recipe = get_recipe(recipe_name, lr=0.005 if learning_rate is None else learning_rate,
                                **settings.recipe_overrides())
        self.G = _CondGenerator(recipe.z_dim, n_cond, data_dim)
        self.D = _CondCritic(data_dim, n_cond)
        deterministic_orthogonal_(self.G, seed=seed)
        deterministic_orthogonal_(self.D, seed=seed + 1)
        if settings is not None and settings.generator_output_init_gain != 1.0:
            with torch.no_grad():
                self.G.net[-1].weight.mul_(settings.generator_output_init_gain)
        self.G.to(self.device)
        self.D.to(self.device)
        prior = None
        if settings is not None:
            if settings.stratified_prior:
                from particlegan.priors import StratifiedSamplingManipulator

                sampler = StratifiedSamplingManipulator(recipe.num_particles, jitter_std=0.)
                prior = recipe.make_prior(sigma=settings.prior_sigma, manipulators=[sampler])
            else:
                prior = recipe.make_prior(sigma=settings.prior_sigma)
            prior.to(self.device)
        self.trainer = GANTrainer(recipe, self.G, self.D, prior=prior, seed=seed, serial_backward=True)
        self.prior = self.trainer.prior
        self._rng = np.random.default_rng(seed)

    def _set_cond(self, idx: int) -> None:
        self.G.cond.zero_()
        self.G.cond[idx] = 1.0
        self.D.cond.copy_(self.G.cond)

    def fit(
        self, X: np.ndarray, cond: np.ndarray, steps: int = 300, *,
        min_condition_rows: int = 32, after_step: Callable[[int], None] | None = None,
        replay_batches: int = 0,
        on_batch: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        if min_condition_rows < 1:
            raise ValueError("min_condition_rows must be positive")
        if replay_batches and replay_batches != self.trainer.completed_steps:
            raise ValueError("batch replay must match the restored trainer's update count")
        by_cond = [np.flatnonzero(cond == k) for k in range(self.n_cond)]
        order = [k for k, indices in enumerate(by_cond) if len(indices) >= min_condition_rows]
        if not order:
            raise ValueError(f"training needs at least {min_condition_rows} rows in one condition")
        data = torch.tensor(X, dtype=torch.float32, device=self.device)
        batch_size = self.trainer.recipe.batch_size
        # A restored trainer has its own RNG state. Replay the inexpensive NumPy
        # draws from the original seed to recover the data cursor and label order.
        for s in range(replay_batches + steps):
            if s % len(order) == 0:
                self._rng.shuffle(order)
            k = order[s % len(order)]
            ix = by_cond[k]
            pick = self._rng.choice(ix, size=batch_size, replace=len(ix) < batch_size)
            if s < replay_batches:
                continue
            if on_batch is not None:
                on_batch(k, pick)
            self._set_cond(k)
            rows = torch.as_tensor(pick, device=self.device)
            self.trainer.step(data.index_select(0, rows))
            if after_step is not None:
                after_step(self.trainer.completed_steps)

    @torch.no_grad()
    def sample(self, cond_idx: int, n: int, seed: int = 999) -> np.ndarray:
        self._set_cond(cond_idx)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        out = self.trainer.sample(n, generator=gen, output_noise=False)
        return out.cpu().numpy().astype(np.float64)


def fit_unconditional(X: np.ndarray, steps: int = 300, seed: int = 0) -> ConditionalPGAN:
    """A ParticleGAN over a single distribution (condition count 1)."""
    model = ConditionalPGAN(X.shape[1], 1, seed=seed)
    model.fit(X, np.zeros(len(X), dtype=int), steps=steps)
    return model


# ---------------------------------------------------------------- metrics

def energy_distance(a: np.ndarray, b: np.ndarray, max_n: int | None = 512,
                    seed: int = 0) -> float:
    """Energy distance between two samples (subsampled for speed).

    This is the V-statistic: the within-sample means include the zero
    self-distances, which adds about mean(|a-a'|)/len(a) + mean(|b-b'|)/len(b).
    With 256 draws the generated term grows with the generator's spread, so
    arms that differ in spread_ratio carry slightly different offsets. See
    energy_distance_unbiased for the U-statistic on the same subsample.
    """
    rng = np.random.default_rng(seed)
    if max_n is not None and len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    if max_n is not None and len(b) > max_n:
        b = b[rng.choice(len(b), max_n, replace=False)]
    a = torch.tensor(a, dtype=torch.float64)
    b = torch.tensor(b, dtype=torch.float64)
    dab = torch.cdist(a, b).mean()
    daa = torch.cdist(a, a).mean()
    dbb = torch.cdist(b, b).mean()
    return float(2 * dab - daa - dbb)


def energy_distance_unbiased(a: np.ndarray, b: np.ndarray, max_n: int | None = 512,
                             seed: int = 0) -> float:
    """U-statistic energy distance on the same subsample as energy_distance.

    Within-sample means exclude self-pairs, so the estimate is unbiased for
    the population energy distance and does not depend on the draw count.
    It can be slightly negative when the two distributions match.
    """
    rng = np.random.default_rng(seed)
    if max_n is not None and len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    if max_n is not None and len(b) > max_n:
        b = b[rng.choice(len(b), max_n, replace=False)]
    return energy_distances_to_donors(a, [b])[0]


def energy_distances_to_donors(reference, donors) -> list[float]:
    """Compute U-statistics for full donor samples against one fixed reference.

    Each distinct within-reference pair is evaluated once for the entire
    cohort. pdist excludes self-pairs and cdist includes all cross-pairs.
    """
    from scipy.spatial.distance import cdist, pdist

    if len(reference) < 2:
        raise ValueError("the unbiased energy distance needs at least two rows per sample")
    within_ref = pdist(reference).mean()
    scores = []
    for donor in donors:
        if len(donor) < 2:
            raise ValueError("the unbiased energy distance needs at least two rows per sample")
        scores.append(float(2 * cdist(reference, donor).mean() - within_ref - pdist(donor).mean()))
    return scores


def shift_cosine(gen_cond: np.ndarray, gen_ctrl: np.ndarray,
                 real_cond: np.ndarray, real_ctrl: np.ndarray) -> float:
    """Cosine between generated and real condition-vs-control mean shifts."""
    g = gen_cond.mean(0) - gen_ctrl.mean(0)
    r = real_cond.mean(0) - real_ctrl.mean(0)
    denom = np.linalg.norm(g) * np.linalg.norm(r)
    if denom == 0:
        return 0.0
    return float(g @ r / denom)


# ---------------------------------------------------------------- baselines

def mean_shift_prediction(ctrl: np.ndarray, train_cond: np.ndarray) -> np.ndarray:
    """Linear/moment baseline: control cells + the train-estimated mean shift.

    This is the moment-matching class of baseline that AMM-style results
    (Genes 2026) show is embarrassingly strong on distribution distances;
    a generative claim that cannot beat it is not a claim.
    """
    shift = train_cond.mean(0) - ctrl.mean(0)
    return ctrl + shift


def pca_fit_transform(X: np.ndarray, n_comp: int = 30, seed: int = 0):
    """Deterministic PCA via SVD on centered data. Returns (projected, parts).

    This fits the basis on every row of ``X``. When some rows are scored
    as held-out donors, use ``pca_fit`` on the training rows and
    ``pca_apply`` on all rows instead.
    """
    parts = pca_fit(X, n_comp)
    return pca_apply(X, parts), parts


def pca_fit(X_train: np.ndarray, n_comp: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic PCA basis from training rows only. Returns (mean, comps).

    Mirrors the training-donor projection in ``psychad.project_profiles``:
    the centering mean and the SVD come from ``X_train`` alone.
    """
    mean = X_train.mean(0)
    _, _, vt = np.linalg.svd(X_train - mean, full_matrices=False)
    return mean, vt[:n_comp]


def pca_apply(X: np.ndarray, parts: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Project any rows onto a basis from ``pca_fit``."""
    mean, comps = parts
    return (X - mean) @ comps.T


def standardize(X: np.ndarray) -> np.ndarray:
    return standardize_apply(X, standardize_fit(X))


def standardize_fit(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column (mean, sd) from training rows only."""
    return X_train.mean(0), X_train.std(0) + 1e-8


def standardize_apply(X: np.ndarray, parts: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    mu, sd = parts
    return (X - mu) / sd


# ---------------------------------------------------------------- inference

def _group_codes(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    names, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return names, codes


def grouped_permutations(labels, groups=None, *, within=None, n_perm: int = 2000,
                         seed: int = 0):
    """Yield label vectors permuted at the level of whole groups (donors).

    With ``groups=None`` each unit is permuted on its own. With ``groups``
    every unit of one donor receives the labels of one other donor, so the
    records of a donor (for example its AnG and LEC rows) stay together.

    If ``labels`` are constant within each group, donors are exchanged
    freely. If they differ within a group (for example a per-region
    target), pass ``within`` (for example the region of each unit): a donor
    is then exchanged only with donors that have the same set of ``within``
    keys, and unit (d, k) receives the label of unit (pi(d), k). Each
    (group, within) pair must identify one unit.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or n_perm < 1:
        raise ValueError("supply a nonempty label vector and a positive permutation count")
    if groups is not None and np.shape(groups) != labels.shape:
        raise ValueError("groups and labels must identify the same units")
    if within is not None and (groups is None or np.shape(within) != labels.shape):
        raise ValueError("within must identify a key for every grouped unit")
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_perm):
            yield labels[rng.permutation(len(labels))]
        return
    _, codes = _group_codes(groups)
    n_groups = codes.max() + 1
    if within is None:
        _, first = np.unique(codes, return_index=True)
        group_label = labels[first]
        if not np.array_equal(group_label[codes], labels):
            raise ValueError(
                "labels differ within a group; pass `within` to permute per-key blocks")
        for _ in range(n_perm):
            yield group_label[rng.permutation(n_groups)][codes]
        return
    within = np.asarray(within).astype(str)
    lookup = {}
    for i, (g, k) in enumerate(zip(codes, within)):
        if (g, k) in lookup:
            raise ValueError("each (group, within) pair must identify one unit")
        lookup[g, k] = i
    pattern = {}
    for g in range(n_groups):
        pattern.setdefault(tuple(sorted(k for (h, k) in lookup if h == g)), []).append(g)
    strata = [np.array(members) for members in pattern.values()]
    for _ in range(n_perm):
        target = np.arange(n_groups)
        for members in strata:
            target[members] = members[rng.permutation(len(members))]
        source = np.array([lookup[target[g], k] for g, k in zip(codes, within)])
        yield labels[source]


def permutation_pvalue(stat_fn: Callable[[np.ndarray], float], labels, groups=None, *,
                       within=None, n_perm: int = 2000, seed: int = 0,
                       alternative: str = "greater") -> dict:
    """Monte Carlo permutation p-value for ``stat_fn(labels)``.

    Labels are permuted by ``grouped_permutations`` (whole donors when
    ``groups`` is given). The p-value counts the observed statistic as one
    of the permutations, ``(1 + #{null >= observed}) / (n_perm + 1)``, so it
    is never 0 and is valid at any ``n_perm``. ``alternative`` is
    "greater", "less" or "two-sided" (absolute values about 0).

    A non-finite observed statistic raises ValueError: every comparison
    with NaN is False, so it would otherwise give the smallest possible
    p-value. A non-finite null statistic is counted as a hit (the
    conservative choice) and reported in ``n_nonfinite_null``; the null
    summaries use the finite values only.
    """
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(f"unknown alternative {alternative!r}")
    observed = stat_fn(np.asarray(labels))
    if observed is None or not np.isfinite(observed):
        raise ValueError(f"observed statistic is not finite ({observed})")
    observed = float(observed)
    null = np.array([stat_fn(perm) for perm in grouped_permutations(
        labels, groups, within=within, n_perm=n_perm, seed=seed)], dtype=float)
    finite = np.isfinite(null)
    if alternative == "greater":
        hits = np.sum(null[finite] >= observed - 1e-12)
    elif alternative == "less":
        hits = np.sum(null[finite] <= observed + 1e-12)
    else:
        hits = np.sum(np.abs(null[finite]) >= abs(observed) - 1e-12)
    hits += int(np.sum(~finite))
    return {
        "observed": observed,
        "p": float((1 + hits) / (n_perm + 1)),
        "null_mean": float(null[finite].mean()) if finite.any() else None,
        "null_q95": float(np.quantile(null[finite], 0.95)) if finite.any() else None,
        "n_perm": int(n_perm),
        "n_nonfinite_null": int(np.sum(~finite)),
    }


def donor_bootstrap_ci(stat_fn: Callable[[np.ndarray], float], groups, *,
                       n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI that resamples whole donors.

    Each replicate draws donors with replacement and passes ``stat_fn`` the
    unit indices of every drawn donor (a donor drawn twice contributes its
    units twice), so all records of a donor move together. Replicates where
    ``stat_fn`` returns None or a non-finite value (for example an AUROC
    with only one class drawn) are dropped and counted.
    """
    _, codes = _group_codes(groups)
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(len(members), size=len(members))
        value = stat_fn(np.concatenate([members[g] for g in pick]))
        if value is not None and np.isfinite(value):
            values.append(float(value))
    values = np.array(values)
    if not len(values):
        raise ValueError("no bootstrap replicate produced a finite statistic")
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return {"lo": float(lo), "hi": float(hi), "n_valid": int(len(values)),
            "n_boot": int(n_boot), "n_donors": len(members)}
