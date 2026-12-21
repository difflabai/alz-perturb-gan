"""Recover variances from training participants and the original locked contrasts."""

from unittest.mock import patch

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_model as model
    from calibration_core import HERE, D, read, unit
with local_imports():
    import context_data as cd
require_local(model, cd)
MODES = list(cd.PAIRS)
MAIN = "formation" if D == "osteo" else "tissue"


def denom(x, w):
    if not np.isfinite(x).all() or w.shape != (2, len(x)) or (w < 0).any():
        raise ValueError("Invalid training groups")
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-11)
    mu = w @ x
    v = np.sum(
        [weight @ ((x - m) ** 2) for m, weight in zip(mu, w, strict=True)], axis=0
    )
    if np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("Invalid scale")
    return np.where(v == 0, 1.0, np.sqrt(v))


def tissue(source, cache):
    cd.configuration()
    cd.frozen()
    parts = []
    original = cd.views

    def collect(sp, x, beta, w, files):
        z = original(sp, x, beta, w, files)
        active = (w > 0).any(axis=0)
        # Center separately in the two groups. No variance from a held donor.
        sd = denom(x.to_numpy(float)[active], w[:, active])
        parts.append(z[MODES].divide(sd, axis=0))
        return z

    with local_imports(), patch.object(cd, "views", collect):
        raw = cd.average(source, cache)
    if len(parts) != 3:
        raise ValueError("Training fold missing")
    obs = read(cd.OUT / "differences.csv.gz").set_index("gene", verify_integrity=True)
    pd.testing.assert_frame_equal(raw[MODES], obs, rtol=1e-11, atol=1e-12)
    return (sum(parts) / len(parts)).loc[obs.index], obs


def formation(folder):
    with local_imports():
        import formation_profiles as fp
    require_local(fp)
    h, g = fp.frozen()
    x, _, genes = fp.f.data(folder)
    ids = read(fp.P / "profile_map.csv.gz")
    np.testing.assert_array_equal(g, genes)
    np.testing.assert_array_equal(ids.target, g)
    use = (~ids.gene.duplicated(keep=False) & ids.gene.ne("")).to_numpy()
    cols = pd.Index(ids.gene[use], name="gene")
    weights = np.kron(np.eye(2), np.full((1, 16), 1 / 16))
    rows, checks = [], []
    for k, train, _, _ in fp.f.jobs():
        if not k.endswith("-16"):
            continue
        vals = np.concatenate([x[t, train] for t in [0, -1]])
        sd = denom(vals, weights)
        t = h[k]
        v = np.stack(
            [t[m if m != "generated" else f"generated_{fp.LAST}"] for m in MODES],
            axis=1,
        )
        np.testing.assert_allclose(
            (weights @ vals)[1] - (weights @ vals)[0], v[:, 0], rtol=1e-11, atol=1e-12
        )
        rows.append(v / sd[:, None])
        checks.append(v)
    if len(rows) != 5:
        raise ValueError("Missing formation fold")
    z = np.mean(checks, axis=0)
    np.testing.assert_array_equal(z, np.column_stack([fp.average(h)[k] for k in MODES]))
    return tuple(
        pd.DataFrame(a[use], index=cols, columns=MODES).sort_index()
        for a in (np.mean(rows, axis=0), z)
    )


def reference():
    if D == "copd":
        h = read(HERE / "controls/profiles.csv.gz").set_index(
            "gene", verify_integrity=True
        )
        out = h[["delta_" + k for k in MODES]].copy()
    elif D == "osteo":
        h = read(HERE / "blood/axes.csv.gz").set_index("gene", verify_integrity=True)
        out = h[["56815_full_" + k for k in MODES]].copy()
        out.iloc[:, 0] = h["56815_full_complete"]
    else:
        h = read(cd.OUT / "differences.csv.gz").set_index("gene", verify_integrity=True)
        h.index = h.index.str.upper()
        out = h.loc[read(HERE / "predicted/genes.csv.gz").gene, MODES]
    out.columns = MODES
    if not out.index.is_unique or len(out) != model.a.EXPECTED[D][1]:
        raise ValueError("Ambiguous or changed drug test axis")
    np.testing.assert_equal(
        model.a.digest(unit(-out.direct.to_numpy(), center=D != "copd")),
        read(HERE / "calibration/assay.csv").axis_sha.item(),
    )
    return out


def all_views(source, cache):
    data = {"tissue": tissue(source, cache)}
    if D == "osteo":
        data["formation"] = formation(cache)
    for k, (z, h) in data.items():
        for name, t in [(k, z), (k + "_plain", h)]:
            if not t.index.is_unique or not np.isfinite(t).all().all():
                raise ValueError("Nonfinite tissue")
            yield name, t
    yield "assay", reference()
