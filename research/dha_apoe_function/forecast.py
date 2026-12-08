"""Freeze the source effect-modification forecasts and quantify pilot sampling uncertainty."""

import argparse

import numpy as np

from source import GROUPS, ROOT, read, save


def contrasts(m):
    n, c = m[2] - m[0], m[3] - m[1]
    return n, c, c / n, 2 * (c - n) / (c + n)


def forecast():
    rows = read("pilot_points.csv")
    groups = [
        np.array([float(r["csf_dha_change_ug_ml"]) for r in rows if r["group"] == g])
        for g in GROUPS
    ]
    m = np.array([v.mean() for v in groups])
    out = []
    methods = {("empirical", 0, "base", 0): m}
    for var in ("primary", "challenger"):
        for step in (750, 1500, 3000):
            for repeat in (0, 1):
                seedmeans = []
                for seed in (22, 251):
                    with np.load(ROOT / "weights" / f"{var}-{seed}.npz") as a:
                        value = a[f"mean_{step}_{repeat}"]
                    methods[var, step, str(seed), repeat] = value
                    seedmeans.append(value)
                methods[var, step, "mean", repeat] = np.mean(seedmeans, axis=0)
    for (method, step, seed, repeat), v in methods.items():
        n, c, k, interaction = contrasts(v)
        out.append(
            dict(
                method=method,
                updates=step,
                seed=seed,
                repeat=repeat,
                **dict(zip(GROUPS, v, strict=True)),
                noncarrier_effect=n,
                carrier_effect=c,
                carrier_over_noncarrier=k,
                normalized_interaction=interaction,
            )
        )
    common = m.copy()
    d = (m[2:] - m[:2]).mean()
    common[2:] = common[:2] + d
    for name, v, n, c, k, inter in [
        ("common_effect", common, d, d, 1, 0),
        ("equal_arms", np.tile(m[:2], 2), 0, 0, "", ""),
    ]:
        out.append(
            dict(
                method=name,
                updates=0,
                seed="base",
                repeat=0,
                **dict(zip(GROUPS, v, strict=True)),
                noncarrier_effect=n,
                carrier_effect=c,
                carrier_over_noncarrier=k,
                normalized_interaction=inter,
            )
        )
    rng = np.random.default_rng(614)
    b = np.stack(
        [rng.choice(v, size=(50000, len(v)), replace=True).mean(1) for v in groups]
    )
    boots = contrasts(b)
    ci = []
    for k, value in zip(
        (
            "noncarrier_effect",
            "carrier_effect",
            "carrier_over_noncarrier",
            "normalized_interaction",
        ),
        boots,
        strict=True,
    ):
        lo, hi = np.quantile(value, [0.025, 0.975])
        ci.append({"quantity": k, "lower": lo, "upper": hi})
    return out, ci


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    out, ci = forecast()
    save("locked_forecasts.csv", out, args.write)
    save("source_bootstrap.csv", ci, args.write)
