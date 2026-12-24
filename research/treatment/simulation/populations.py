"""Recompute every learned particle. Donor arrays never leave this process."""

import json
import sys
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from screen import BONE, N_FOLDS, N_GENES, RECIPE, SEEDS, STUDY, TISSUE, V17, read, sha

ARCHIVE = V17 / "formulation_check"


def raw(source, cache):
    """Use the matching archived preprocessing pipeline for each tissue."""
    import context_data as c

    if STUDY == "alz":
        import age_fit as age
        import h5py
        import shared_data as data
        import shared_fit

        with h5py.File(source / "psychad-neurons.h5ad") as h:
            columns = data.columns(h["var"])
        x, label = data.psychad(source, columns, read(data.ROOT / "genes.csv"))
        for fold in shared_fit.FOLDS:
            sp, mean, meta = data.verify(cache, fold)
            np.testing.assert_array_equal(sp.labels, label)
            z = (x[sp.genes].to_numpy() - mean) @ sp.dual
            np.testing.assert_allclose(z, sp.coord, atol=1e-5, rtol=1e-5)
            yield sp, x, z, c.balanced(len(x), age.strata(sp, meta))
    elif STUDY == "copd":
        import lung_data as data

        t = data.cache(cache, data.STUDY)
        x = pd.DataFrame(t["x"], columns=t["genes"])
        for fold in data.FOLDS:
            sp, _, _ = data.training(cache, fold)
            np.testing.assert_array_equal(sp.labels, t["label"])
            yield sp, x, sp.coord, c.donor_weights(sp)
    elif BONE:
        import formation_fit as form

        x, _, genes = form.data(source)
        ids = read(form.P / "profile_map.csv.gz")
        np.testing.assert_array_equal(genes, ids.target)
        use = ids.shared & ~ids.gene.duplicated(keep=False) & ids.gene.ne("")
        for job in form.jobs():
            if job[0].endswith("-16"):
                sp, a, _ = form.space(x, genes, job)
                tab = pd.DataFrame(a[:, use.to_numpy()], columns=ids.gene[use])
                yield sp, tab, sp.coord, c.donor_weights(sp)


def generate(sp, seed, archive):
    import torch
    from v17 import Conditional

    name = f"models/{TISSUE}-{sp.name}-{seed}.npz"
    path = ARCHIVE / name
    if archive["outputs"][name] != sha(path):
        raise ValueError("Archive hash mismatch")
    with np.load(path, allow_pickle=False) as state:
        info = json.loads(state["receipt"].item())
        expected = {
            "disease": STUDY,
            "fold": sp.name,
            "recipe": RECIPE,
            "release": "0.19.1",
            "signature": sp.signature(),
            "seed": seed,
            "tissue": TISSUE,
        }
        if (
            any(info[k] != v for k, v in expected.items())
            or state["status"].item() != "completed"
        ):
            raise ValueError("Wrong model or training split")
        np.testing.assert_array_equal(state["counts_3000"], [96000, 96000])
        z = torch.from_numpy(state["centers"])
        if z.shape != (64, 16):
            raise ValueError("Incomplete support")
        model = Conditional(16, 8).eval()
        model.net.load_state_dict(
            {k: torch.from_numpy(state["net." + k]) for k in model.net.state_dict()}
        )
        with torch.inference_mode():
            result = np.stack(
                [
                    model(z, torch.full((64,), k, dtype=torch.long)).numpy()
                    for k in (0, 1)
                ]
            )
        if result.shape != (2, 64, 8) or not np.isfinite(result).all():
            raise ValueError("Invalid output")
        np.testing.assert_array_equal(result, state["support_3000"])
        return result.astype(float), archive["outputs"][name]


@dataclass
class Clouds:
    start: np.ndarray
    target: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        if self.start.shape[1] != self.target.shape[1]:
            raise ValueError("Different columns")
        for v, w in ((self.start, self.a), (self.target, self.b)):
            if (
                v.ndim != 2
                or len(v) != len(w)
                or not len(w)
                or not np.isfinite(v).all()
                or (w <= 0).any()
            ):
                raise ValueError("Invalid population")
            np.testing.assert_allclose(w.sum(), 1, atol=1e-12)

    @classmethod
    def weighted(cls, rows, weights):
        i, j = (0, 1) if BONE else (1, 0)
        a, b = weights[i], weights[j]
        return cls(rows[a > 0], rows[b > 0], a[a > 0], b[b > 0])

    @classmethod
    def uniform(cls, points):
        left, right = points if BONE else points[::-1]
        return cls(
            left,
            right,
            np.full(len(left), 1 / len(left)),
            np.full(len(right), 1 / len(right)),
        )

    def means(self):
        return Clouds(
            (self.a @ self.start)[None, :],
            (self.b @ self.target)[None, :],
            np.ones(1),
            np.ones(1),
        )

    def gap(self):
        return np.linalg.norm(self.b @ self.target - self.a @ self.start)

    def gains(self, directions, scales):
        """All cross-pairs with their original masses. No pairing by particle index."""
        d2 = cdist(self.start, self.target, metric="sqeuclidean")
        weight = self.a[:, None] * self.b[None, :]
        reference = np.sum(weight * np.sqrt(d2))
        if not np.isfinite(reference) or reference < 1e-12:
            raise ValueError("No starting separation")
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, rtol=1e-9)
        x, y = directions @ self.start.T, directions @ self.target.T
        out = np.empty((len(scales), len(x)))
        for lo in range(0, len(x), 32):
            group = slice(lo, lo + 32)
            proj = x[group, :, None] - y[group, None, :]
            for i, size in enumerate(scales):
                steps = d2 + size * size + 2 * size * proj
                if steps.min() < -1e-9:
                    raise ValueError("Invalid distances")
                dist = np.sqrt(np.maximum(steps, 0))
                moved = np.einsum("ijk,jk->i", dist, weight)
                out[i, group] = 100 * (reference - moved) / reference
        return reference, out


def populations(genes, source, cache):
    import torch
    from particlegan import get_recipe

    if version("particlegan") != "0.20.0" or get_recipe(RECIPE).name != RECIPE:
        raise ValueError("Use the pinned inference release and formulation")
    if not __debug__:
        raise ValueError("Run with the project's input assertions enabled")
    sys.path.insert(0, str(V17))
    import context_data as c

    if c.HERE != V17 or c.D != STUDY:
        raise ValueError("Different project")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = json.loads((ARCHIVE / "profiles.json").read_text())
    assert archive["project"] == STUDY
    seen = set()
    for sp, frame, z, w in raw(source, cache):
        c.audit(w, sp)
        training = np.isin(sp.donor, sp.train)
        if (
            sp.name in seen
            or np.intersect1d(sp.train, sp.test).size
            or np.any(w[:, ~training])
        ):
            raise ValueError("Repeated fold or held donor")
        seen.add(sp.name)
        keep = genes.intersection(frame.columns, sort=False)
        if len(keep) != N_GENES or not keep.is_unique or not frame.columns.is_unique:
            raise ValueError("Changed RNA coverage")
        # Fit the inverse linear projection using the training partition only.
        data = frame.loc[:, keep].to_numpy(float)
        beta = c.coefficient(z[training], data[training])
        direct = Clouds.weighted(data, w)
        compressed = Clouds.weighted(sp.coord.astype(float) @ beta, w)
        counts = [len(np.unique(sp.donor[row > 0])) for row in w]
        particles, files = {}, {}
        for seed in SEEDS:
            support, digest = generate(sp, seed, archive)
            particles[seed] = Clouds.uniform(support @ beta)
            files[seed] = digest
        yield sp.name, keep, direct, compressed, particles, files, counts
    if len(seen) != N_FOLDS:
        raise ValueError("Missing fold")
