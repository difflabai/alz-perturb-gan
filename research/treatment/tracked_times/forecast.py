"""Fit baselines and lock all held forecasts before opening 24, 32 or 40 hours."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge

from features import MORE, SIZES, from_values, task
from learn import scale, transform
from panels import (
    CODE,
    FEATURES,
    GROUP,
    HERE,
    SEEDS,
    SLOTS,
    VIEWS,
    dump,
    mass,
    read,
    verify,
)

ID = ["key", "family", "band", "spid", "level"]
COLS = ["endpoint", "size", "method", "seed", "fit", "trained", "families"]
BASE = "Ridge same line"
FULL = "Ridge all"
MEAS = "Ridge measured"
TREE = "Tree early"
EFFECT = "ParticleGAN 1200"


def direct(t, x, code, extras):
    q = mass(t)
    y = t.target.to_numpy()
    result = {}

    def fit(name, fields, model="ridge"):
        a = t[fields].to_numpy()
        b = x[fields].to_numpy()
        if model == "tree":
            predictor = HistGradientBoostingRegressor(
                max_leaf_nodes=15,
                max_iter=100,
                early_stopping=False,
                random_state=22,
                min_samples_leaf=20,
                learning_rate=0.08,
                l2_regularization=1,
            )
        else:
            mu, sd = scale(a, q)
            a, b = (a - mu) / sd, (b - mu) / sd
            predictor = (
                LinearRegression()
                if model == "linear"
                else Ridge(alpha=1, solver="cholesky")
            )
        result[name] = predictor.fit(a, y, sample_weight=q).predict(b)

    same = ["log_level", *(v for v in FEATURES if v[0] == code[0])]
    all_early = ["log_level", *FEATURES]
    measured = [*all_early, *VIEWS[:5], "Measured mix"]
    fit(BASE, same)
    fit("Ridge early", all_early)
    fit(MEAS, measured)
    fit(FULL, SLOTS)
    fit(TREE, all_early, "tree")
    fit("Tree measured", measured, "tree")
    fit("Tree all", SLOTS, "tree")
    if extras:
        result["Mean level"] = np.full(len(x), np.average(y, weights=q))
        result["Carry 16"] = x[code + "_16"].to_numpy()
        result["Carry 8"] = x[code + "_8"].to_numpy()
        fit("Calibrated 16", [code + "_16"], "linear")
        fit("Concentration", ["log_level"], "linear")
        fit(
            "Ridge other line", ["log_level", *(v for v in FEATURES if v[0] != code[0])]
        )
        fit("Ridge views", VIEWS)
        fit("Ridge views measured", VIEWS[:5] + ["Measured mix"])
        for view in MORE:
            result[view] = x[view].to_numpy()
    return result


def pg(t, x, code):
    q = mass(t)
    mu, sd = scale(t[SLOTS].to_numpy(), q)
    y = t.target.to_numpy()
    runs = {}
    for seed in SEEDS:
        r = read(f"chosen_{code}_{seed}.csv")
        meta = json.loads((HERE / f"search_{code}_{seed}.json").read_text())
        np.testing.assert_allclose(mu, meta["center"], rtol=1e-12)
        np.testing.assert_allclose(sd, meta["sd"], rtol=1e-12)
        if code != meta["endpoint"] or seed != meta["seed"]:
            raise ValueError("wrong generator")
        for _, row in r.iterrows():
            variant = int(row.measured)
            w = row[SLOTS].to_numpy(float)
            a = transform(t, variant, mu, sd) @ w
            b = transform(x, variant, mu, sd) @ w
            fitted = row.intercept + a * row.slope
            np.testing.assert_allclose(
                np.average(fitted, weights=q),
                np.average(y, weights=q),
                rtol=1e-10,
                atol=1e-10,
            )
            method = row.method + ["", " measured", " zeroed"][variant]
            runs[method, seed, row["mode"]] = row.intercept + b * row.slope
    return runs


def name(method, seed):
    return method + (f" ({seed})" if seed else "")


def forecast(size):
    z = from_values(read("components_" + size + ".csv.gz"))
    base = z.fold.between(0, 2) if size == "tune" else z.role.eq("development")
    test = z.role.eq("listed")
    if set(z[base].family) & set(z[test].family):
        raise ValueError("family leak")
    rows = []
    blocks = []
    for code in CODE:
        t = task(z[base], code)
        x = task(z[test], code)
        if len(x) != 3946 or x.target.notna().any() or t.target.isna().any():
            raise ValueError("held responses")
        t = t.sort_values(GROUP, ignore_index=True)
        pred = {
            (k, 0, "baseline"): v for k, v in direct(t, x, code, size == "100").items()
        }
        if size == "tune":
            pred.update(pg(t, x, code))
        f = x[ID].copy().assign(endpoint=code, size=size)
        for (method, seed, mode), y in pred.items():
            if not np.isfinite(y).all():
                raise ValueError("nonfinite")
            rows.append(
                [code, size, method, seed, mode, t.key.nunique(), t.family.nunique()]
            )
            f[name(method, seed)] = y
        blocks.append(f)
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(rows, columns=COLS)


def run(check):
    verify()
    rows = []
    for size in SIZES:
        forecasts, r = forecast(size)
        dump(f"predictions_{size}.csv.gz", forecasts, check)
        rows.append(r)
        print(size, len(forecasts), len(r), flush=True)
    dump("fits.csv", pd.concat(rows, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
