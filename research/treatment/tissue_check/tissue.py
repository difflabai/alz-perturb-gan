"""Apply the unchanged disease axes to aggregate changes from independent sources."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
N = 5000
P = 10000
SEED = 20261217
VIEWS = ["direct", "separate"]
PRIMARY = {
    "copd": "fluticasone_6mo",
    "osteo": "centrifuged",
    "alz": "bumetanide_vehicle",
}
PAIRED = "paired"
CULTURE = "culture"


def read(name):
    return pd.read_csv(
        ROOT / name,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
        float_precision="round_trip",
    )


def stamp(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(file, tab, check=False):
    p = HERE / file
    if isinstance(tab, dict):
        b = (
            json.dumps(tab, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
    else:
        b = tab.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    if p.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if p.read_bytes() != b:
            raise ValueError("Stale " + file)
    else:
        p.write_bytes(b)


def opposite(delta, axis):
    a = axis - axis.mean()
    d = delta - np.mean(delta, axis=-1, keepdims=True)
    size = np.linalg.norm(a)
    if not size > 0 or not np.isfinite(d).all():
        raise ValueError("Nonfinite or absent direction")
    projection = -(d @ a) / size
    length = np.linalg.norm(d, axis=-1)
    cos = projection / np.where(length > 0, length, 1.0)
    return cos, projection


def samples(arms, design):
    a = np.flatnonzero(arms == 1)
    b = np.flatnonzero(arms == 0)
    if (
        len(a) < 2
        or (design != PAIRED and len(b) < 2)
        or (design == PAIRED and len(b))
        or len(a) + len(b) != len(arms)
    ):
        raise ValueError("Bad arms")
    u = np.eye(len(arms))
    w = u[a].mean(0)
    if len(b):
        w = w - u[b].mean(0)
    leave = []
    for j in range(len(arms)):
        z = u[a[a != j]].mean(0)
        if len(b):
            z = z - u[b[b != j]].mean(0)
        leave.append(z)
    if design == CULTURE:
        return w, np.array(leave), None, None
    rng = np.random.default_rng(SEED)
    boot = rng.multinomial(len(a), np.ones(len(a)) / len(a), size=N) @ u[a] / len(a)
    if len(b):
        boot -= (
            rng.multinomial(len(b), np.ones(len(b)) / len(b), size=N) @ u[b] / len(b)
        )
        reorder = np.argsort(rng.random((P, len(arms))), axis=1)
        perm = w[reorder]
    else:
        perm = rng.choice([-1, 1], size=(P, len(a))) * w
    return w, np.array(leave), boot, perm


def account(axis, x, w, leave, boot, perm):
    # Use a small Gram matrix to resample participants without exporting any of them.
    q = axis.to_numpy(float)
    j = np.flatnonzero(np.isfinite(q) & axis.index.isin(x.columns))
    if len(j) < 0.8 * np.isfinite(q).sum():
        raise ValueError("Under 80% shared")
    y = x[axis.index[j]].to_numpy(float)
    a = q[j]
    v = w @ y
    c, f = opposite(v, a)
    if np.std(v) == 0:
        raise ValueError("Empty response")
    omit = np.argmax(np.abs((v - v.mean()) * (a - a.mean())))
    after, _ = opposite(np.delete(v, omit), np.delete(a, omit))
    drop, _ = opposite(leave @ y, a)
    report = {
        "finite": int(np.isfinite(q).sum()),
        "genes": len(j),
        "cosine": float(c),
        "projection": float(f),
        "leave_min": float(drop.min()),
        "leave_max": float(drop.max()),
        "top_gene": axis.index[j[omit]],
        "without_gene": float(after),
    }
    if boot is not None:
        m = y - y.mean(axis=1, keepdims=True)
        g = m @ m.T
        p = -(m @ (a - a.mean())) / np.linalg.norm(a - a.mean())
        bp = boot @ p
        length = np.sqrt(np.clip(((boot @ g) * boot).sum(1), 0, None))
        if length.min() <= 0:
            raise ValueError("Zero resampled length")
        np.testing.assert_allclose(
            [w @ p, w @ p / np.sqrt(w @ g @ w)], [f, c], atol=1e-11
        )
        report["low"], report["high"] = np.quantile(bp / length, [0.025, 0.975])
        report["projection_low"], report["projection_high"] = np.quantile(
            bp, [0.025, 0.975]
        )
        report["p"] = (1 + (np.abs(perm @ p) >= abs(w @ p) - 1e-13).sum()) / (
            len(perm) + 1
        )
    return report


def evaluate(data, check):
    contrasts = read("repurpose/contrasts.csv.gz").set_index("gene")
    if not contrasts.index.is_unique or len(contrasts) != 978:
        raise ValueError("Gene universe")
    if STUDY == "copd" and len(contrasts.columns) != 8:
        raise ValueError("Smoking sensitivities")
    rows = []
    profiles = []
    aux = []
    for item in data:
        key, study, arm, design, scale, x, flags, info = item
        a = np.asarray(flags, int)
        if len(a) != len(x) or not x.columns.is_unique:
            raise ValueError("Misaligned")
        w, leave, boot, perm = samples(a, design)
        header = {
            "key": key,
            "study": study,
            "drug": arm,
            "design": design,
            "scale": scale,
            "treated": int(a.sum()),
            "control": int(len(a) - a.sum()) if design != PAIRED else len(a),
            "primary": scale == "original" and key == PRIMARY[STUDY],
        }
        info = {**header, **info}
        aux.append(info)
        cols = contrasts.index.intersection(x.columns, sort=False)
        if scale == "original":
            profiles.append(
                pd.DataFrame(
                    {"key": key, "gene": cols, "delta": w @ x[cols].to_numpy()}
                )
            )
        views = contrasts.columns if scale == "original" and STUDY == "copd" else VIEWS
        for name in views:
            report = account(contrasts[name], x, w, leave, boot, perm)
            if STUDY == "alz" and info["paired_sets"]:
                if info["paired_sets"] != 2 or a.tolist() != [1, 1, 0, 0]:
                    raise ValueError("Unpaired sets")
                genes = (
                    contrasts[name].dropna().index.intersection(x.columns, sort=False)
                )
                t = x[genes].to_numpy()
                for j in (0, 1):
                    report["set_" + str(j + 1)] = float(
                        opposite(
                            t[j] - t[j + 2], contrasts.loc[genes, name].to_numpy()
                        )[0]
                    )
            rows.append({**header, "direction": name, **report})
    report = pd.DataFrame(rows)
    moves = pd.concat(profiles, ignore_index=True)
    if moves.duplicated(["key", "gene"]).any():
        raise ValueError("Duplicate profile")
    if sum(report.primary & report.direction.eq("direct")) != 1:
        raise ValueError("Primary mismatch")
    emit("results.csv", report, check)
    emit("design.csv", pd.DataFrame(aux), check)
    emit("changes.csv.gz", moves, check)
    emit(
        "basis.json",
        {
            p: stamp(ROOT / p)
            for p in [
                "repurpose/contrasts.csv.gz",
                "repurpose/freeze.json",
                "formulation.source.json",
                "individual_wells/cutoffs.csv",
            ]
        },
        check,
    )
    print(STUDY, report.shape, len(moves), flush=True)
    print(
        report[report.scale.eq("original") & report.direction.isin(VIEWS)][
            ["key", "direction", "genes", "cosine", "leave_min", "leave_max"]
            + (["p"] if "p" in report else [])
        ]
        .round(4)
        .to_string(index=False)
    )


def review(check):
    source = read(HERE / "changes.csv.gz")
    scores = read(HERE / "results.csv")
    c = read("repurpose/contrasts.csv.gz").set_index("gene")
    for r in scores[scores.scale.eq("original")].itertuples():
        g = source[source.key.eq(r.key)].set_index("gene").delta
        x = pd.concat([g, c[r.direction]], axis=1, join="inner").dropna()
        if len(x) != r.genes or x.delta.nunique() < 2:
            raise ValueError("Duplicate or missing")
        np.testing.assert_allclose(-x.corr().iloc[0, 1], r.cosine, rtol=0, atol=1e-12)
    for k, v in json.loads((HERE / "basis.json").read_text()).items():
        if stamp(ROOT / k) != v:
            raise ValueError("Archived hash")
    primary = scores[scores.primary & scores.direction.isin(VIEWS)]
    ok = bool(
        STUDY != "alz"
        and primary.cosine.gt(0).all()
        and primary.query('direction=="direct"').iloc[0].p < 0.05
        and primary.leave_min.gt(0).all()
        and primary.without_gene.gt(0).all()
    )
    emit(
        "decision.json",
        {
            "study": STUDY,
            "primary": PRIMARY[STUDY],
            "clears_tissue_check": ok,
            "independent_participants": STUDY != "alz",
            "changes_lab_decisions": False,
        },
        check,
    )
    print("Checked", STUDY, len(scores), "comparisons. Primary tissue control", ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    if args.data:
        from extract_study import datasets

        evaluate(datasets(args.data), args.check)
    review(args.check)
