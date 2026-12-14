"""Study loaders and deterministic outer splits. Never export participants."""

import importlib.util
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ("alz", "osteo", "copd")
PREVIOUS = (
    "020f245ac19a4289b78654a3a91e6bab5c952c0b908ca4addcd332cce98b41c9",
    "996bdf5e734e33c2c97bd727a29b7e8124bf0f796deef34479bdc2b72e108cb7",
)


def digest(u):
    return sha256(np.asarray(u, dtype="<f8").tobytes()).hexdigest()


def hashed(value, domain="activity-outcomes-v17"):
    return sha256(f"{domain}/{value}".encode()).hexdigest()


def reader(repo, relative):
    path = Path(os.environ[repo]) / "research/treatment" / relative
    spec = importlib.util.spec_from_file_location("patients_" + repo, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class Study:
    disease: str
    features: np.ndarray
    outcome: np.ndarray
    key: np.ndarray
    block: np.ndarray
    fold: np.ndarray
    panels: dict
    arm: np.ndarray

    def validate(self):
        n = len(self.outcome)
        if not (
            self.features.shape[0] == n == len(set(self.key))
            and set(self.outcome) == {0, 1}
        ):
            raise ValueError("Invalid study")
        if any(
            x.shape != (n,)
            for x in [self.outcome, self.key, self.fold, self.arm, self.block]
        ):
            raise ValueError("Row alignment")
        if np.isinf(self.features).any():
            raise ValueError("Unexpected feature")
        for b in np.unique(self.block):
            if len(set(self.fold[self.block == b])) != 1:
                raise ValueError("Split a block")
        if any(
            not set(v) <= set(range(self.features.shape[1]))
            for v in self.panels.values()
        ):
            raise ValueError("Invalid features")
        return self

    def inputs(self, fold, size):
        if size not in ("half", "full") or fold not in self.fold:
            raise ValueError("Unknown split")
        train = self.fold != fold
        if size == "half":
            # Choose the prefix of a hash permutation closest to half the full training count.
            units, counts = np.unique(self.block[train], return_counts=True)
            index = np.argsort([hashed(b, "half-" + self.disease) for b in units])
            num = np.argmin(abs(2 * np.cumsum(counts[index]) - sum(counts))) + 1
            train &= np.isin(self.block, units[index[:num]])
        hold = self.fold == fold
        if set(self.block[train]) & set(self.block[hold]):
            raise ValueError("Held group leaked")
        y = self.outcome[train].astype(float)
        if set(y) != {0, 1}:
            raise ValueError("Training outcome constant")
        return Split(
            self.features[train],
            y,
            self.features[hold],
            sha256("".join(self.key[train]).encode()).hexdigest(),
            self.panels,
        )


@dataclass(frozen=True)
class Split:
    # Intentionally no evaluation outcomes, identifiers or group membership.
    train: np.ndarray
    y: np.ndarray
    test: np.ndarray
    training_keys: str
    panels: dict

    def raw(self, panel="main"):
        idx = self.panels[panel]
        return self.train[:, idx], self.test[:, idx]

    def scaled(self, panel="main"):
        return standardize(*self.raw(panel))

    def joint(self):
        x, xt = self.scaled()
        return np.column_stack([x, (self.y - self.y.mean()) / self.y.std()]), xt


def standardize(x, xt):
    if np.isnan(x).all(axis=0).any():
        raise ValueError("No training median")
    median = np.nanmedian(x, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("No training median")
    a = np.where(np.isnan(x), median, x)
    b = np.where(np.isnan(xt), median, xt)
    mu, sd = a.mean(axis=0), a.std(axis=0)
    sd[sd == 0] = 1
    return (a - mu) / sd, (b - mu) / sd


def alz(folder):
    src = reader("AD", "rivastigmine/endpoints.py")
    d = src.read(folder / "adclinical/patch.xlsx")
    src.verify(d)
    d = d.assign(key=d.SubjectID.map(hashed)).sort_values("key").reset_index(drop=True)
    block = d.SubjectID.str[:2]
    sizes = block.value_counts().to_dict()
    totals = [0, 0]
    folds = {}
    for k in sorted(sizes, key=lambda k: (-sizes[k], hashed(k))):
        i = int(totals[0] > totals[1])
        folds[k] = i
        totals[i] += sizes[k]
    if totals != [99, 99] or len(folds) != 20:
        raise ValueError("Original split changed")
    cols = ["ADCSADL", "ADAScog", "Group"]
    cols += [k for k in src.FEATURES if k not in cols]
    x = d[cols].to_numpy(float)
    x[:, 2] -= 1
    panels = {"main": [0, 1, 2], "scores": [0, 1], "all_clinical": list(range(18))}
    data = Study(
        "alz",
        x,
        (~src.joint(d)).to_numpy(int),
        d.key.to_numpy(),
        block.to_numpy(),
        block.map(folds).to_numpy().astype(str),
        panels,
        np.zeros(len(d), int),
    ).validate()
    old = data.inputs("1", "full")
    if (old.training_keys, digest(old.joint()[0])) != PREVIOUS:
        raise ValueError("The PR 90 training IDs or joint matrix differ")
    return data


def osteo(folder):
    src = reader("BONE", "pharmacogenetics/source.py")
    z = src.load(folder / "clinical")
    cols = src.GENES + src.BASE
    keys = np.array([hashed(i, "spine") for i in range(len(z))])
    panels = {
        "main": list(range(6)),
        "clinical": list(range(6, 12)),
        "fdps": [cols.index("FDPS")],
        "combined": list(range(12)),
    }
    return Study(
        "osteo",
        z[cols].to_numpy(float),
        z.GROUP.to_numpy(int),
        keys,
        keys,
        z.NATION.to_numpy(),
        panels,
        np.zeros(len(z), int),
    ).validate()


def copd(folder):
    src = reader("LUNG", "activity/trials.py")
    t = src.load(folder / "rehab", "acbt")
    cols = ["extra", "walk", "cat", "d12", "mmrc", "fev1", "ratio", "female", "bmi"]
    arms = t.extra.to_numpy(int)
    keys = np.empty(len(t), dtype="<U64")
    folds = np.zeros(len(t), int)
    for a in (0, 1):
        ix = np.flatnonzero(arms == a)
        keys[ix] = [hashed(i, f"walking-{a}") for i in range(len(ix))]
        folds[ix[np.argsort(keys[ix])]] = np.arange(len(ix)) % 5
    event = (t.walk_post - t.walk < 25) | (t.cat - t.cat_post < 2)
    panels = {"main": [0, 1, 2], "all_clinical": list(range(len(cols)))}
    return Study(
        "copd",
        t[cols].to_numpy(float),
        event.to_numpy(int),
        keys,
        keys,
        folds.astype(str),
        panels,
        arms,
    ).validate()


def studies():
    root = Path(os.environ["SOURCE"])
    return {
        name: fn(root) for name, fn in zip(DATASETS, [alz, osteo, copd], strict=True)
    }


def cache():
    p = Path(os.environ["REVIEW"]).resolve()
    if any(
        (Path(os.environ[k]).resolve() in [p, *p.parents])
        for k in ("AD", "BONE", "LUNG")
    ):
        raise ValueError("Place the cache outside the repositories")
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    if p.stat().st_mode & 0o077:
        raise ValueError("Private cache directory must be mode 700")
    return p


if __name__ == "__main__":
    for name, study in studies().items():
        for fold in sorted(set(study.fold)):
            print(
                name,
                fold,
                "half/full/held",
                len(study.inputs(fold, "half").y),
                len(study.inputs(fold, "full").y),
                sum(study.fold == fold),
            )
