"""Replay the frozen target fits with fixed, equal weight for observed trials."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_evaluate as e
require_local(e)
p, m, a, P, D = e.p, e.m, e.a, e.P, e.D
s, t, f = p.s, p.t, p.f
OUT = P / "mix"
PLAN = p.HERE / "TARGET_MIX_PLAN.md"
LOCK = OUT / "evaluation.json"
SIMPLE = [*p.SIMPLE, "structure_or_slope", "same_structure_slope"]
METHOD = [
    "target",
    "mixed",
    "limited",
    "both_original",
    "both_real",
    "both_mixed",
    "both_limited",
]
ALL = [*SIMPLE, *METHOD]
CONTROL = [*SIMPLE, "target", "both_real", "both_original"]
FILES = [
    "spread",
    "individual",
    "comparisons",
    "errors",
    "by_seed",
    "omissions",
    "per_drug",
    "conditional",
]


def moments(z, w):
    if not (
        np.isfinite(z).all()
        and w.shape == (len(z),)
        and z.ndim == 2
        and z.shape[1] == 3
        and np.isclose(w.sum(), 1)
        and (w > 0).all()
    ):
        raise ValueError("Unexpected inputs")
    mu = w @ z
    cov = ((z - mu) * w[:, None]).T @ (z - mu)
    sd = np.sqrt(np.diag(cov))
    return sd, cov[0, 2], (z[:, 0] * w) @ z[:, 2]


def analyze_draw(data, g):
    z, w, q = data["z"], data["w"], data["query"]
    if g.shape != (a.N, 3) or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Three axes required")
    u = np.ones(a.N) / a.N
    sd, xy, prod = moments(z, w)
    np.testing.assert_allclose(sd, 1, rtol=1e-10)
    np.testing.assert_allclose(xy, prod, atol=1e-13)
    G, c, h = moments(g, u)
    limit = np.max(np.abs(z[:, :-1]), axis=0)
    bounded = np.clip(q, -limit, limit)
    zz = np.vstack([z, g])
    weights = np.r_[0.5 * w, 0.5 * u]
    joint = {**data, "z": zz, "w": weights}
    pure = p.line(data, g)[0]
    actual = p.line(data)[0]
    mix = p.line(joint)[0]
    cap = p.line({**joint, "query": bounded})[0]
    stats = {
        "clinical_sd": G[0],
        "modifier_sd": G[1],
        "outcome_sd": G[2],
        "lost": bool(min(G) < 0.1),
        "training_covariance": xy,
        "generated_covariance": c,
        "generated_product": h,
        "clinical_bound": limit[0],
        "modifier_bound": limit[1],
    }
    return stats, pd.DataFrame(
        {
            "generated": pure,
            "observed": actual,
            "mixed": mix,
            "limited": cap,
            "checked_x": q[:, 0],
            "checked_modifier": q[:, 1],
            "capped_x": bounded[:, 0],
            "capped_modifier": bounded[:, 1],
        }
    )


def draws(root, x):
    blocks = []
    checks = []
    for k in range(m.K):
        tr, held, train = t.inputs(x, "target", k)
        held = p.extend(held, k)
        data = t.encode(tr, held, "generated")
        np.testing.assert_array_equal(data["z"], train["z"])
        for seed in p.SEEDS:
            run, history, _ = p.check_one(root, x, "target", k, seed)
            if run["status"] != "ok" or history[-1]["step"] != p.FINAL:
                raise ValueError("Missing primary fit")
            g = p.p.replay(root, "target", k, seed, history[-1], 3)
            info, block = analyze_draw(data, g)
            checks.append(
                dict(
                    fold=k,
                    seed=seed,
                    drugs=run["drugs"],
                    draws=history[-1]["draws"],
                    **info,
                )
            )
            block["trial"] = held.trial.to_numpy()
            block["seed"] = seed
            block["fold"] = k
            blocks.append(block)
    return pd.DataFrame(checks), pd.concat(blocks, ignore_index=True)


def combine(target, structure):
    if len(target) != len(structure) or not target.index.equals(structure.index):
        raise ValueError("Alignment")
    return pd.concat([target, structure], axis=1).mean(axis=1)


def bridge(df, raw):
    if len(raw) != len(df) * len(p.SEEDS) or raw.duplicated(["trial", "seed"]).any():
        raise ValueError("Missing or duplicate forecasts")
    out = df.copy()
    out["union"] = out.covered | out.structure
    out["structure_or_slope"] = out.structure_line.where(out.structure, out.origin)
    out["same_structure_slope"] = out.structure_origin.where(out.structure, out.origin)
    out["both_real"] = combine(
        out.line_generated.where(out.covered), out.structure_line
    )
    for seed in p.SEEDS:
        one = raw[raw.seed.eq(seed)]
        tab = out[["trial", "fold"]].merge(
            one, on=["trial", "fold"], validate="1:1", how="left"
        )
        if tab.isna().any().any():
            raise ValueError("Loss of primary data")
        tab.index = out.index
        known = out.covered
        np.testing.assert_allclose(
            tab.loc[known, "generated"],
            out.loc[known, f"target_{seed}"],
            atol=1e-13,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            tab.loc[known, "observed"],
            out.loc[known, "line_generated"],
            atol=1e-13,
            rtol=1e-12,
        )
        for name, method in [
            ("generated", "both_original"),
            ("mixed", "both_mixed"),
            ("limited", "both_limited"),
        ]:
            out[f"{method}_{seed}"] = combine(
                tab[name].where(known), out.structure_line
            )
            if name != "generated":
                out[f"{name}_{seed}"] = tab[name].where(known, out[f"clinical_{seed}"])
        if seed == p.SEEDS[0]:
            out["limited_clinical"] = tab.checked_x.ne(tab.capped_x)
            out["limited_modifier"] = tab.checked_modifier.ne(tab.capped_modifier)
        out[f"both_real_{seed}"] = out.both_real
    for name in METHOD:
        z = out[[f"{name}_{seed}" for seed in p.SEEDS]].mean(axis=1, skipna=False)
        if name in ("target", "both_real"):
            np.testing.assert_allclose(
                out[name], z, rtol=1e-12, atol=1e-13, equal_nan=True
            )
        else:
            out[name] = z
    if (
        not out.both_mixed.notna().equals(out.union)
        or not np.isfinite(out.loc[out.union, ALL].to_numpy()).all()
    ):
        raise ValueError("Missing comparison")
    return out


def wins(v, ten=False):
    val = v["both_mixed"]
    best = min(v[c] for c in CONTROL)
    return bool(val < best and (not ten or val <= 0.9 * best))


def grade(data):
    active = data[~data.external & data.union].copy()
    cases = {
        "union": active,
        "target": active[active.covered],
        "both": active[active.covered & active.structure],
        "added": active[active.new],
    }
    if data.external.any():
        cases["outside"] = data[data.external]
    scores = []
    for panel, tab in cases.items():
        scores.extend(e.summary(panel, tab, ALL))
    seeds = []
    for seed in p.SEEDS:
        z = active.copy()
        for name in METHOD:
            z[name] = z[f"{name}_{seed}"]
        v = e.metrics(z, ALL)
        seeds.append(dict(seed=seed, better=wins(v), **v))
    omissions = []
    for key in sorted(set(active.family)):
        z = active[active.family.ne(key)]
        v = e.metrics(z, ALL)
        omissions.append(dict(omitted=key, drugs=z.key.nunique(), better=wins(v), **v))
    errors = e.metrics(active, ALL)
    gates = pd.DataFrame(
        [
            {"test": "ten_percent", "passed": wins(errors, True)},
            {"test": "both_seeds", "passed": all(k["better"] for k in seeds)},
            {"test": "all_omissions", "passed": all(k["better"] for k in omissions)},
        ]
    )
    per = (
        active.groupby("key")
        .agg(
            drug=("drug", "first"),
            family=("family", "first"),
            support=("support", "first"),
            trials=("trial", "size"),
        )
        .join(e.loss(active, ALL))
        .reset_index()
    )
    return [
        pd.DataFrame(scores),
        pd.DataFrame(seeds),
        pd.DataFrame(omissions),
        per,
        gates,
    ]


def manifest():
    keys = [Path(__file__), PLAN, e.LOCK, p.LOCK, *[OUT / (k + ".csv") for k in FILES]]
    return {str(k.relative_to(p.HERE)): s.digest(k) for k in keys}


def check_saved():
    a.publish(LOCK, manifest(), True)
    e.run(True)
    saved = pd.read_csv(OUT / "comparisons.csv", float_precision="round_trip")
    raw = pd.read_csv(OUT / "individual.csv", float_precision="round_trip")
    base = pd.read_csv(P / "comparisons.csv", float_precision="round_trip")
    z = bridge(base, raw)
    pd.testing.assert_frame_equal(saved, z, check_exact=True)
    for key, df in zip(FILES[3:], grade(z), strict=True):
        a.publish(OUT / (key + ".csv"), df, True)


def run(root, check):
    e.run(True)
    info, raw = draws(root, m.freeze())
    base = pd.read_csv(P / "comparisons.csv", float_precision="round_trip")
    z = bridge(base, raw)
    for key, df in zip(FILES, [info, raw, z, *grade(z)], strict=True):
        a.publish(OUT / (key + ".csv"), df, check)
    a.publish(LOCK, manifest(), check)
    check_saved()
    print(D, "draws with a narrow axis", info.lost.sum(), len(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.root and args.wheel:
        f.setup()
        a.release.audit(args.wheel)
        run(args.root, args.check)
    elif not args.root and not args.wheel and args.check:
        check_saved()
    else:
        parser.error(
            "Pass both --wheel and --root for inference, or only --check for saved results."
        )
