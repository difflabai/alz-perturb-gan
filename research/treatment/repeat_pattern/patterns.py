"""Train ridge forecasts on disjoint development families and technical plates."""

import argparse
import hashlib
import math

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve

from data import (
    ALPHAS,
    BANKS,
    KEY,
    STUDY,
    archive,
    check,
    file_sha,
    mass,
    roster,
    target,
    write,
)

PINS = {
    "copd": [
        "ac13571d53f8119afc0ad6b68a6fe62b629c1fd1ee71020dc3fc6060677751bf",
        "e26896d988c19647f262c3f0c53c1d2598b2c35aeee96cd4f8c1e001a0c1c74c",
    ],
    "osteo": [
        "d58c3f008d7d3e1c1d9d10d09795ed38636d24a9f98f1866b4173783c29fba78",
        "82f630237f1d952439aa0b695d1fe70ba80f92236a33ecb27c58c6cb3174ee78",
    ],
    "alz": [
        "fdc24c364ccea5f1b256953670a1bb360de04e1b7648b1c69781d0e5a3ac2a49",
        "2d4922d8f250a27e525fd2c47d1b0f8b53cac07b47ac72bba66938f5b497953e",
    ],
}


def profiles():
    mats = []
    for i, training in enumerate([True, False]):
        path = archive(training)
        if file_sha(path) != PINS[STUDY][i]:
            raise ValueError("Check inputs in " + str(path))
        mats.append(np.load(path, allow_pickle=False))
    return mats


def transform(x, method):
    y = x - x.mean(axis=1, keepdims=True)
    n = np.linalg.norm(y, axis=1, keepdims=True)
    if not np.all(n > 0):
        raise ValueError("Flat vector")
    if method == "magnitude":
        return y / np.sqrt(y.shape[1])
    if method == "signed":
        return np.sign(y) / np.sqrt(y.shape[1])
    y = y / n
    if method == "unit":
        return y
    if method == "clipped":
        y = np.clip(y, -2 / np.sqrt(x.shape[1]), 2 / np.sqrt(x.shape[1]))
        return y / np.linalg.norm(y, axis=1, keepdims=True)
    raise ValueError(method)


def ridge(x, y, w, alpha):
    # Solve all requested penalties in one factorization.
    X = np.sqrt(w[:, None]) * x
    b = np.sqrt(w) * y
    dual = len(X) < X.shape[1]
    gram = X @ X.T if dual else X.T @ X
    rhs = b if dual else X.T @ b
    if len(alpha) > 1:
        s, v = eigh(gram, check_finite=True)
        co = v @ ((v.T @ rhs)[:, None] / (s[:, None] + np.array(alpha)[None, :]))
    else:
        co = solve(gram + alpha[0] * np.eye(len(gram)), rhs, assume_a="pos")[:, None]
    return X.T @ co if dual else co


def fit(tr, te, x, z, mode="full", replace=None):
    # No outcome from te is accessed. Only visible scores, log level and its own RNA profile.
    if len(tr) != len(x) or len(te) != len(z):
        raise ValueError("alignment")
    if set(tr.family) & set(te.family) or set(tr.key) & set(te.key):
        raise ValueError("cross fit")
    w = mass(tr)
    y = target(tr)
    out = {}

    def design(t, cols):
        return np.column_stack([np.ones(len(t)), t[cols].to_numpy(float)])

    def linear(cols):
        a, b = design(tr, cols), design(te, cols)
        proj = np.linalg.pinv(a * np.sqrt(w[:, None])) * np.sqrt(w[None, :])
        return a, b, proj, b @ (proj @ y)

    def gene(co, method="unit", alphas=ALPHAS, shuffle=None):
        a, b, pred, intercept = co
        u = transform(x, method)
        v = transform(z, method)
        ufit = pred @ u
        coef = ridge(u - a @ ufit, y - a @ (pred @ y), w, alphas)
        normal = intercept[:, None] + (v - b @ ufit) @ coef
        if shuffle is not None:
            out["shuffled"] = intercept[:, None] + (v[shuffle] - b @ ufit) @ coef
        return normal

    simple = linear(["log level", "direct"])
    measured = linear(["log level", "direct", "adjusted"])
    ref = linear(["log level", "direct", "separate", "adjusted"])
    out["simple"] = simple[3]
    out["ref"] = ref[3]
    out["measured"] = measured[3]
    out["profiles"] = gene(ref, shuffle=replace)
    if mode == "curve":
        return out
    out["pure"] = gene(measured)

    def components(measure):
        mu = np.full(len(te), np.average(y, weights=w))
        avg = mu.copy()
        for k in sorted(np.floor(tr["log level"]).unique()):
            train = np.floor(tr["log level"]) == k
            avg[np.floor(te["log level"]) == k] = np.average(y[train], weights=w[train])
        last = measured if measure else ref
        gen_col = "direct" if measure else "separate"
        candidates = np.column_stack(
            [
                mu,
                te.direct,
                simple[3],
                last[3],
                measured[3],
                avg,
                linear(["log level", "adjusted"])[3],
                linear(["log level", gen_col])[3],
                out["pure" if measure else "profiles"],
                *[
                    gene(last, method, [10])
                    for method in ["clipped", "signed", "magnitude"]
                ],
            ]
        )
        assert (
            candidates.shape == (len(te), len(BANKS)) and np.isfinite(candidates).all()
        )
        return candidates

    out["bank"] = components(False)
    if mode == "full":
        out["swap"] = components(True)
    return out


def folds(tr, x, mode="full", subset=False):
    f = tr.fold.to_numpy()
    out = {}
    jobs = []
    if subset:
        for h in range(3):
            jobs.append(((f != h) & (f < 3), f == h))
        jobs.append((f < 3, f >= 3))
    else:
        for h in range(5):
            jobs.append((f != h, f == h))
    counts = np.zeros(len(f), int)
    for fit_ix, held_ix in jobs:
        q = fit(tr[fit_ix], tr[held_ix], x[fit_ix], x[held_ix], mode)
        counts[held_ix] += 1
        for name, arr in q.items():
            if name not in out:
                out[name] = np.empty((len(f), *arr.shape[1:]))
            out[name][held_ix] = arr
    assert (counts == 1).all()
    return out


def at(tr, pct):
    ids = []
    for _, g in tr.groupby("fold"):
        keys = sorted(
            set(g.family),
            key=lambda k: hashlib.sha256(("pattern-1712|" + k).encode()).digest(),
        )
        ids.extend(keys[: math.ceil(pct * len(keys) / 100)])
    return tr.family.isin(ids).to_numpy()


def swap_index(te):
    # Keep swaps within the visible plate and dose. No sample from another plate.
    group = te.reset_index(drop=True)
    rng = np.random.default_rng(17032026)
    ix = np.arange(len(group))
    for _, g in group.groupby(["rna_plate", "pert_dose"]):
        if g.key.duplicated().any():
            raise ValueError("duplicate drug")
        p = rng.permutation(g.index)
        ix[p] = np.roll(p, 1)
    for col in ["side", "rna_plate", "pert_dose"]:
        np.testing.assert_array_equal(group[col], group.iloc[ix][col])
    return ix


def choose(tr, pred):
    z = np.average((pred - target(tr)[:, None]) ** 2, axis=0, weights=mass(tr))
    ix = min(range(len(z)), key=lambda k: (z[k], -ALPHAS[k]))
    return ix, z


def precision(x):
    return np.round(x, 12)


def bank_frame(df, matrix):
    base = df[KEY].reset_index(drop=True)
    return pd.concat([base, pd.DataFrame(precision(matrix), columns=BANKS)], axis=1)


def assemble(tr, te, x, z):
    check(tr, te)
    reports = []
    direct = te[KEY].copy()
    for pct in [25, 50, 75, 100]:
        take = at(tr, pct)
        train = tr[take]
        a = x[take]
        full = pct == 100
        mode = "full" if full else "curve"
        sh = swap_index(te) if full else None
        cv = folds(train, a, mode)
        final = fit(train, te, a, z, mode, replace=sh)
        stem = "" if full else " " + str(pct) + "%"
        direct["Reference" + stem] = precision(final["ref"])
        for which, col in [("profiles", "Profile")] + (
            [("pure", "Profile measured")] if full else []
        ):
            ix, loss = choose(train, cv[which])
            for i, err in enumerate(loss):
                reports.append(
                    {
                        "test_side": int(te.side.iloc[0]),
                        "percent": pct,
                        "drugs": train.key.nunique(),
                        "families": train.family.nunique(),
                        "model": col,
                        "penalty": ALPHAS[i],
                        "selected": i == ix,
                        "excess_loss": float(np.round(err, 15)),
                    }
                )
            direct[col + stem] = precision(final[which][:, ix])
            if full and which == "profiles":
                direct["Shuffled pattern"] = precision(final["shuffled"][:, ix])
                direct["replacement"] = te.iloc[sh].key.to_numpy()
    # Three-fold selection, then final five-fold calibration. Labels are not exported in this bank.
    start = folds(tr, x, "pick", True)
    banks = {
        "propose": bank_frame(tr, start["bank"]),
        "calibrate": bank_frame(tr, cv["bank"]),
        "visible": bank_frame(te, final["bank"]),
        "swapped": bank_frame(te, final["swap"]),
    }
    return banks, direct, pd.DataFrame(reports)


def run(verify):
    dev, test = roster()
    dx, tx = profiles()
    out = {}
    for side in [0, 1]:
        use = dev.side.ne(side).to_numpy()
        show = test.side.eq(side).to_numpy()
        banks, results, settings = assemble(dev[use], test[show], dx[use], tx[show])
        for name, item in {
            **banks,
            "profile_scores": results,
            "settings": settings,
        }.items():
            out.setdefault(name, []).append(item)
        print(STUDY, "held plate side", side, flush=True)
    for name, frames in out.items():
        merged = pd.concat(frames, ignore_index=True)
        if name != "settings":
            assert not merged.duplicated(KEY).any()
            merged = merged.sort_values(KEY, ignore_index=True)
        write(name + (".csv" if name == "settings" else ".csv.gz"), merged, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
