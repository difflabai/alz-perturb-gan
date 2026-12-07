"""Test frozen Welsh effects on the first twelve eligible English birth months."""

import argparse
import json

import numpy as np
from wales import ROOT

from model import save


def compare(data, methods, pre, origin, signal):
    month = data["birth_month"]
    risk = data[signal]
    train = (month < 0) & (month >= -pre)
    target = (month >= origin) & (month < 12 + origin)
    x = month[target]
    observed = risk[target]
    yfit = np.polyfit(month[train], risk[train], 1)
    projected = np.polyval(yfit, x)
    methods_out = {}
    for name, s in methods.items():
        est = projected + s["shift_pp"]
        relative = projected * s["risk_ratio"]
        const = np.full_like(x, risk[train].mean() + s["shift_pp"])
        methods_out[name] = {}
        for k, forecast in [
            ("absolute", est),
            ("relative", relative),
            ("constant", const),
        ]:
            err = forecast - observed
            methods_out[name][k] = {
                "mae_pp": float(abs(err).mean()),
                "bias_pp": float(err.mean()),
            }
            if pre == 24 and origin == 0 and signal == "risk_percent":
                methods_out[name][k]["forecasts"] = forecast.tolist()
    return {
        "n_train": int(train.sum()),
        "months": x.tolist(),
        "observed": observed.tolist(),
        "slope_pp_per_month": yfit[0],
        "cutoff": yfit[1],
        "methods": methods_out,
    }


def run():
    d = np.genfromtxt(ROOT / "england.csv", names=True, delimiter=",")
    assert np.array_equal(d["birth_month"], np.arange(-96, 97))
    methods = json.loads((ROOT / "forecasts.json").read_text())["methods"]
    panel = {}
    for signal in ("risk_percent", "dot_risk_percent"):
        for pre in (12, 24, 36):
            for origin in (0, 1):
                panel[f"{signal}_{pre}_{origin}"] = compare(
                    d, methods, pre, origin, signal
                )
    # Use completed 13-month windows entirely before eligibility to estimate the
    # mean deviation for each birth month from the local age trend.
    y = d["risk_percent"][:96]
    residual = y[6:-6] - np.convolve(y, np.ones(13) / 13, mode="valid")
    months = d["birth_month"][6:90].astype(int) % 12
    seasonal = np.array([residual[months == m].mean() for m in range(12)])
    seasonal -= np.mean(seasonal)
    main = panel["risk_percent_24_0"]
    seasonal_mae = {
        name: float(
            np.mean(
                np.abs(
                    np.array(row["absolute"]["forecasts"]) + seasonal - main["observed"]
                )
            )
        )
        for name, row in main["methods"].items()
    }
    available = []
    for cutoff in range(-72, -11, 12):
        shifted = d.copy()
        shifted["birth_month"] -= cutoff
        p = compare(shifted, methods, 24, 0, "risk_percent")
        available.append(
            {
                "relative_birth_month": cutoff,
                "zero_shift_bias_pp": p["methods"]["zero"]["absolute"]["bias_pp"],
            }
        )
    diag = []
    for n in (12, 24, 36):
        out = panel[f"risk_percent_{n}_0"]["methods"]
        best = min(
            ("zero", "empirical", "published_wales"),
            key=lambda k: out[k]["absolute"]["mae_pp"],
        )
        diag.append(
            {
                "months": n,
                "best_simple": best,
                "ratio_primary_to_best": out["primary_3000"]["absolute"]["mae_pp"]
                / out[best]["absolute"]["mae_pp"],
            }
        )
    return {
        "evaluations": panel,
        "comparators": diag,
        "advances": all(
            v["ratio_primary_to_best"] < (0.9 if v["months"] == 24 else 1.0)
            for v in diag
        ),
        "historical_september_placebos": available,
        "birth_month_residuals_from_september_pp": seasonal.tolist(),
        "seasonal_mae_pp": seasonal_mae,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save("scores.json", run(), a.write)
