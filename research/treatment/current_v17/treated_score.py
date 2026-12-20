"""Re-estimate the same drug-response comparisons on three nested gene sets."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import context_data as cd
from context_data import HERE, ROOT, D, publish, read

OTHER = ROOT / "tissue_check"
FOLDER = HERE / "treated"
sys.path.insert(0, str(OTHER))
import tissue as old

# Loading extract_study can add a different directory containing tissue.py.
if Path(old.__file__).resolve() != OTHER / "tissue.py":
    raise ImportError("Wrong study for treatment scoring")
import extract_study as studies

if Path(studies.__file__).resolve() != OTHER / "extract_study.py":
    raise ImportError("Wrong treatment data")

PRIMARY = {"copd": "FOR/BUD", "osteo": "centrifuged", "alz": "bumetanide_vehicle"}[D]
REPEAT = {
    "copd": "fluticasone_6mo",
    "osteo": "enriched",
    "alz": "bumetanide_untreated",
}[D]
PANELS = ("panel", "additional", "all")
SOURCES = ("direct", "projected", "generated")
SEED = 20122026


@dataclass
class Study:
    series: str
    key: str
    scale: str
    subset: str
    data: pd.DataFrame
    n1: int
    n0: int
    draws: tuple

    @property
    def main(self):
        return self.scale == "original" and self.subset in ("everyone", "stratified")


def axes():
    cd.configuration()
    cd.frozen()
    t = read(cd.OUT / "differences.csv.gz").set_index("gene", verify_integrity=True)
    orig = read(ROOT / "repurpose/contrasts.csv.gz").gene
    if (
        len(orig) != 978
        or not orig.is_unique
        or list(t) != list(SOURCES)
        or not np.isfinite(t).all().all()
    ):
        raise ValueError("Changed references")
    return t, pd.Index(orig)


def verify_effect(y, w, ref):
    target = ref.set_index("gene", verify_integrity=True).delta
    if len(target) < 600 or not target.index.isin(y.columns).all():
        raise ValueError("Original gene match")
    np.testing.assert_allclose(
        w @ y[target.index].to_numpy(), target, atol=1e-11, rtol=1e-11
    )


def treatment(folder):
    original = read(OTHER / "changes.csv.gz")
    seen = set()
    for key, study, _drug, design, scale, y, flags, _info in studies.datasets(folder):
        a = np.asarray(flags, int)
        if len(y) != len(flags) or not y.columns.is_unique:
            raise ValueError("Input order")
        draws = old.samples(a, design)
        if scale == "original":
            verify_effect(y, draws[0], original[original.key.eq(key)])
            seen.add(key)
        yield Study(
            study,
            key,
            scale,
            "everyone",
            y,
            int(a.sum()),
            len(a) if design == old.PAIRED else int(len(a) - a.sum()),
            draws,
        )
    if seen != set(original.key):
        raise ValueError("Study omitted")


def panels(g, old_genes, min_panel=600, min_extra=5000):
    if not g.is_unique or not old_genes.is_unique:
        raise ValueError("Duplicate gene")
    mask = g.isin(old_genes)
    if mask.sum() < min_panel or (~mask).sum() < min_extra:
        raise ValueError(f"Low coverage {mask.sum()} + {(~mask).sum()}")
    return dict(zip(PANELS, (mask, ~mask, np.ones(len(g), bool)), strict=True))


def opposite(x, a):
    # Each row is an observed change. Columns in a are alternative predictions.
    x = x - x.mean(axis=-1, keepdims=True)
    a = a - a.mean(axis=0)
    lengths = np.linalg.norm(a, axis=0)
    if np.any(lengths < 1e-12) or np.any(np.linalg.norm(x, axis=-1) < 1e-12):
        raise ValueError("Flat direction")
    p = -(x @ a) / lengths
    return p / np.linalg.norm(x, axis=-1, keepdims=True)


def equal_size(delta, a, n, repeats=1000):
    rng = np.random.default_rng(SEED)
    out = []
    for start in range(0, repeats, 50):
        ind = np.stack(
            [
                rng.choice(len(delta), n, replace=False)
                for _ in range(min(repeats - start, 50))
            ]
        )
        x = delta[ind]
        x = x - x.mean(1, keepdims=True)
        z = a[ind]
        z = z - z.mean(1, keepdims=True)
        norm = np.linalg.norm(z, axis=1) * np.linalg.norm(x, axis=1, keepdims=True)
        if (norm <= 0).any():
            raise ValueError("Flat random panel")
        out.append(-(z * x[:, :, None]).sum(1) / norm)
    return np.concatenate(out, axis=0)


def estimate(y, axis, genes, draws):
    w, leave, boot, perm = draws
    x = y - y.mean(axis=1, keepdims=True)
    a = axis - axis.mean(axis=0)
    v = w @ x
    proj = -x @ (a / np.linalg.norm(a, axis=0))
    p = w @ proj
    val = opposite(v, a)
    drop = opposite(leave @ x, a)
    largest = np.argmax(np.abs(v[:, None] * a), axis=0)
    without = [
        opposite(np.delete(v, k), np.delete(a[:, i : i + 1], k, axis=0))[0]
        for i, k in enumerate(largest)
    ]
    fixed = (np.ptp(y, axis=0) == 0).sum()
    base = pd.DataFrame(
        {
            "source": SOURCES,
            "genes": len(v),
            "constant": fixed,
            "constant_fraction": fixed / len(v),
            "score": val,
            "projection": p,
            "leave_min": drop.min(0),
            "leave_max": drop.max(0),
            "largest": genes[largest],
            "without_largest": without,
        }
    )
    b = None
    if boot is not None:
        length = np.sqrt(np.clip(((boot @ (x @ x.T)) * boot).sum(axis=1), 0, None))
        if (length < 1e-12).any():
            raise ValueError("Invalid bootstrap")
        b = (boot @ proj) / length[:, None]
        base["low"], base["high"] = np.quantile(b, [0.025, 0.975], axis=0)
        base["p"] = (1 + (np.abs(perm @ proj) >= np.abs(p) - 1e-13).sum(0)) / (
            1 + len(perm)
        )
    return base, b


def compare(res, draws):
    def get(a):
        key, s = a
        return res[key].score.iat[s], None if draws[key] is None else draws[key][:, s]

    rows = []
    for k, s in [(0, j) for j in range(3)] + [(1, 0), (1, 1)]:
        a = ("all", s if k == 0 else 2)
        b = (("panel" if k == 0 else "all"), s)
        x, p = get(a)
        y, q = get(b)
        item = {
            "source": SOURCES[a[1]],
            "reference": SOURCES[s],
            "reference_panel": b[0],
            "gain": x - y,
        }
        if p is not None:
            item["low"], item["high"] = np.quantile(p - q, [0.025, 0.975])
        rows.append(item)
    return pd.DataFrame(rows)


def analyze(study, reference, orig):
    g = reference.index.intersection(study.data.columns, sort=False)
    y = study.data.loc[:, g].to_numpy(float)
    a = reference.loc[g].to_numpy(float)
    if not np.isfinite(y).all() or not study.data.columns.is_unique:
        raise ValueError("Invalid assay")
    sets = panels(g, orig)
    w = study.draws[0]
    scores = {}
    draws = {}
    tables = []
    for name, mask in sets.items():
        t, z = estimate(y[:, mask], a[mask], g[mask], study.draws)
        scores[name] = t
        draws[name] = z
        v = mask & (np.ptp(y, axis=0) > 0)
        t["variable_genes"] = v.sum()
        t["variable_only"] = opposite(w @ y[:, v], a[v])

        if study.key.startswith("sildenafil_"):
            if len(w) != 4 or not np.array_equal(w, [0.5, 0.5, -0.5, -0.5]):
                raise ValueError("Missing pair")
            for j in range(2):
                t[f"set{j + 1}"] = opposite((y[j] - y[j + 2])[mask], a[mask])
        tables.append(t.assign(panel=name))
    random = equal_size(w @ y, a, sets["panel"].sum())
    vals = scores["panel"].score.to_numpy()
    randoms = pd.DataFrame(
        {
            "source": SOURCES,
            "n": sets["panel"].sum(),
            "repeats": len(random),
            "percentile": 100
            * ((random < vals).mean(0) + 0.5 * (random == vals).mean(0)),
            "median": np.median(random, axis=0),
            "low": np.quantile(random, 0.025, axis=0),
            "high": np.quantile(random, 0.975, axis=0),
        }
    )
    return pd.concat(tables, ignore_index=True), compare(scores, draws), randoms


def decision(data, gains):
    keep = lambda x: x.subset.isin(["everyone", "stratified"]) & x.scale.eq("original")
    rows = data[keep(data) & data.source.eq("generated")]
    a = rows[rows.key.eq(PRIMARY)].set_index("panel", verify_integrity=True)
    b = rows[rows.key.eq(REPEAT) & rows.panel.eq("all")]
    if len(b) != 1 or set(a.index) != set(PANELS):
        raise ValueError("Primary comparison missing")
    flags = {
        "positive": bool(a.at["all", "score"] > 0),
        "leaves": bool(
            a.at["all", "leave_min"] > 0 and a.at["all", "without_largest"] > 0
        ),
        "additional": bool(a.at["additional", "score"] > 0),
        "other_comparison": bool(b.score.iloc[0] > 0),
    }
    if D == "alz":
        for source in SOURCES:
            t = data[
                data.panel.isin(["additional", "all"])
                & data.source.eq(source)
                & data.key.isin([PRIMARY, REPEAT])
            ]
            if len(t) != 8:
                raise ValueError("Expected two scales and two controls")
            flags["consistent_" + source] = bool(
                t[["score", "leave_min", "without_largest"]].gt(0).all().all()
            )
    else:
        x = gains[keep(gains) & gains.source.eq("generated") & gains.key.eq(PRIMARY)]
        r = x[x.reference_panel.eq("all")]
        if len(x) != 3 or len(r) != 2:
            raise ValueError("Missing paired difference")
        flags["permutation"] = bool(a.at["all", "p"] < 0.05)
        flags["beats_panel"] = bool(x[x.reference_panel.eq("panel")].low.iloc[0] > 0)
        flags["favor_more_genes"] = all(
            flags[k]
            for k in ["positive", "leaves", "additional", "permutation", "beats_panel"]
        )
        flags["beats_both"] = bool(r.low.gt(0).all())
        flags["favor_generator"] = (
            flags["favor_more_genes"]
            and flags["beats_both"]
            and flags["other_comparison"]
        )
    return flags


def run(folder, check):
    reference, orig = axes()
    frames = [[], [], []]
    all_studies = list(treatment(folder))

    for s in all_studies:
        header = {
            "study": s.series,
            "key": s.key,
            "scale": s.scale,
            "subset": s.subset,
            "treated": s.n1,
            "reference_n": s.n0,
        }
        print(s.key, s.scale, s.subset, flush=True)
        for f, t in zip(frames, analyze(s, reference, orig), strict=True):
            f.append(t.assign(**header))
    a, b, c = [pd.concat(f, ignore_index=True) for f in frames]
    flags = decision(a, b)
    for table, name in [(a, "response"), (b, "paired"), (c, "sampling")]:
        publish(FOLDER / (name + ".csv"), table, check)
    publish(FOLDER / "decision.json", flags, check)
    print(D, len(a), flags)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)

    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    run(arg.folder, arg.check)
