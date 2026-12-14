"""Score the committed forecasts and test two explanations for microglial RNA."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from anticipate import LIPID, PANEL, REST, SIMPLE, TARGET
from signal_test import covariates
from vascular_model import HERE, TYPES, age_strata, groups, inputs, match, save


def membership(metadata, paired):
    if (
        not paired.is_unique
        or not metadata.index.is_unique
        or not paired.isin(metadata.index).all()
    ):
        raise ValueError("Invalid donor partition")
    others = metadata.index.difference(paired).sort_values()
    if len(others) == 0 or len(others) + len(paired) != len(metadata):
        raise ValueError("Incomplete donor partition")
    return metadata.index.get_indexer(others)


def reserve(folder):
    known, x = inputs(folder)
    raw = {k: groups(folder, k, include_depth=True) for k in TYPES}
    paired = match(raw)
    frame, info, n, key, depth = raw["microglia"]
    take = membership(info, paired)
    df = info.iloc[take]
    y = df.diagnosis.eq("Alzheimer").to_numpy(dtype=int)
    if len(df) != 346 or y.sum() != 203 or set(df.sex) != {"female", "male"}:
        raise ValueError("Wrong reserved stratum")
    a = frame.iloc[take][PANEL].reset_index(drop=True)
    age = age_strata(df.development_stage)
    meta = pd.DataFrame(
        {
            "case": y,
            "female": df.sex.eq("female").to_numpy(dtype=int),
            "age": np.minimum(age, 80),
            "top": age >= 80,
            "microglia_n": n[take],
            "microglia_depth": depth[take],
        }
    )
    digest = hashlib.sha256()
    for data in (meta.to_numpy(dtype=float), age, a.to_numpy(dtype=float)):
        digest.update(np.ascontiguousarray(data).tobytes())
    receipt = {
        "people": len(y),
        "cases": int(y.sum()),
        "controls": int(len(y) - y.sum()),
        "nuclei": int(n[take].sum()),
        "selection_sha256": key,
        "reserved_panel_sha256": digest.hexdigest(),
    }
    return {"paired": (known, x["microglia"][PANEL]), "unpaired": (meta, a)}, receipt


def state(x):
    return np.column_stack([x[LIPID].mean(axis=1), x[REST].mean(axis=1)])


def bootstraps(y, n, seed):
    rng = np.random.default_rng(seed)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Two groups required")
    return np.hstack(
        [
            rng.choice(j, (n, len(j)), replace=True)
            for j in (np.flatnonzero(y == k) for k in (0, 1))
        ]
    )


def differences(x, z, *, seed=1301, draws=5000, extras=False):
    """Intercept and case must occupy the first two columns."""
    if not np.array_equal(z[:, 0], np.ones(len(x))) or len(z) != len(x):
        raise ValueError("Expected one row per person")
    if not np.isfinite(z).all() or not np.isfinite(x[PANEL].values).all():
        raise ValueError("Missing values")
    z = z[:, [True, True, *(np.ptp(z[:, 2:], axis=0) > 0)]]
    y = z[:, 1]
    boot = bootstraps(y, draws, seed)
    features = state(x)
    names = PANEL + (["lipid", "homeostatic"] if extras else [])
    w = x[PANEL].to_numpy()
    a = np.column_stack([w, features]) if extras else w
    both = np.column_stack([z, features])
    if np.linalg.matrix_rank(both) != both.shape[1]:
        raise ValueError("Collinear base design")

    def estimate(sample):
        return np.concatenate(
            [
                (a[sample][y[sample] == 1]).mean(0)
                - (a[sample][y[sample] == 0]).mean(0),
                np.linalg.lstsq(z[sample], a[sample], rcond=None)[0][1],
                np.linalg.lstsq(both[sample], a[sample, 0], rcond=None)[0][1:2],
            ]
        )

    point = estimate(np.arange(len(a)))
    lo, hi = np.quantile(
        np.asarray([estimate(ix) for ix in boot]), [0.025, 0.975], axis=0
    )
    results = pd.DataFrame(
        {
            "gene": names * 2 + [TARGET],
            "model": ["raw"] * len(names) + ["adjusted"] * len(names) + ["state"],
            "delta": point,
            "low": lo,
            "high": hi,
        }
    )
    results["people"] = len(a)
    results["cases"] = int(y.sum())
    return results


def forecasts():
    frame = pd.read_csv(HERE / "forecast.csv", float_precision="round_trip")
    expected = {(k, 0) for k in SIMPLE} | {
        (k, s) for k in ("separate", "conditional") for s in (750, 1500, 3000)
    }
    if (
        len(frame) != len(expected)
        or set(zip(frame.method, frame.step, strict=True)) != expected
        or not np.isfinite(frame[PANEL].to_numpy()).all()
    ):
        raise ValueError("Invalid forecasts")
    return frame


def score(frame, truth):
    actual = (
        truth.loc[truth.model.eq("raw")]
        .set_index("gene")
        .loc[PANEL, "delta"]
        .to_numpy(dtype=float)
    )
    e = frame[PANEL].to_numpy() - actual
    out = frame[["method", "step", TARGET]].copy()
    out["measured"] = actual[0]
    out["absolute"] = np.abs(e[:, 0])
    out["mse"] = (e**2).mean(1)
    ok = out.step.eq(3000)
    for k in ("absolute", "mse"):
        best = out.loc[out.method.isin(SIMPLE), k].min()
        ok &= (out[k] <= 0.90 * best) & (out[k] < best)
    out["passes"] = ok
    return out


def decision(all_rows):
    target = all_rows.loc[all_rows.gene.eq(TARGET)].set_index(["stratum", "model"])
    a = target.loc["unpaired"]
    retained = (
        a.loc["raw", "low"] > 0
        and a.loc["adjusted", "low"] > 0
        and a.loc["adjusted", "delta"] >= 0.5 * target.loc[("paired", "raw"), "delta"]
    )
    distinct = {}
    for label in ("paired", "unpaired"):
        v = target.loc[label]
        distinct[label] = bool(
            v.loc["state", "low"] > 0
            and v.loc["state", "delta"] >= 0.5 * abs(v.loc["adjusted", "delta"])
        )
    return {
        "replicated_in_stratum": bool(retained),
        "state_tests": distinct,
        "retained_and_distinct": bool(retained and all(distinct.values())),
    }


def run(folder, write):
    forecast = forecasts()
    data, receipt = reserve(folder)
    tables = []
    for label, (meta, x) in data.items():
        for threshold in (0, 65, 80):
            keep = meta.age >= threshold
            frame = differences(x.loc[keep], covariates(meta.loc[keep], False))
            if threshold:
                frame = frame.loc[frame.gene.eq(TARGET)].copy()
            tables.append(frame.assign(stratum=label, minimum_age=threshold))
    all_rows = pd.concat(tables, ignore_index=True)
    primary = all_rows.loc[all_rows.minimum_age == 0]
    result = decision(primary)
    error = score(forecast, primary.loc[primary.stratum.eq("unpaired")])
    result["model_advantage"] = bool(error.passes.any())
    save("reserved.json", receipt, write)
    save("replicate.csv", primary, write)
    save("age.csv", all_rows.loc[all_rows.minimum_age > 0], write)
    save("forecast_error.csv", error, write)
    save("replicate.json", result, write)
    print(all_rows[all_rows.gene.eq(TARGET)].round(4).to_string(index=False))
    print(error.round(5).to_string(index=False))
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    run(a.folder, a.write)
