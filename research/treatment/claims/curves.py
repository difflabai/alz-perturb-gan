"""Check published population and curve summaries. Do not synthesize patient rows."""

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from claims import tab
from freeze import output, source

HASH = "08b7d463a4d438bd42d0caf0f10ee177cf0dfc35c682ab4b98c2192219a3c2d1"
DRUGS = ("trazodone", "escitalopram")


def distribution(folder):
    (path,) = list(folder.glob("*41593_2026_2472_MOESM3_ESM.xlsx"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH
    sheet = openpyxl.load_workbook(path, read_only=True, data_only=True)["Table S14"]
    records = list(sheet.values)
    n = np.array(records[2][2:])
    assert n[1:].sum() == n[0] == 59920 and n[2] == 8128
    assert "ATC-N06" in records[1][3]
    groups = defaultdict(list)
    for label, level, total, c, t in records[8:]:
        row = [int(str(z).split()[0]) if z is not None else 0 for z in [total, c, t]]
        assert row[0] == row[1] + row[2]
        groups[label].append((level, *row))
    rows = []
    for name, entries in groups.items():
        a = np.array(entries)
        assert (a[:, 1:].sum(0) == n).all(), name
        scale = a[:, 0]
        if len(scale) == 2:
            assert 0 in scale
            scale = (scale > 0).astype(float)
        else:
            assert name.startswith("charlson_index")
        p = a[:, 2:] / n[1:]
        avg = scale @ p
        var = ((scale[:, None] - avg) ** 2 * p).sum(0)
        rows.append(
            (
                name.split("_indicator")[0].removesuffix(", n (%)"),
                *avg,
                (avg[1] - avg[0]) / np.sqrt(var.mean()),
            )
        )
    assert "mean (SD)" in records[7][0] and "age" in records[7][0]
    params = np.asarray(
        [[float(x) for x in re.findall(r"[0-9.]+", s)] for s in records[7][3:]]
    )
    rows.append(
        (
            "age",
            *params[:, 0],
            (params[1, 0] - params[0, 0]) / np.sqrt(np.mean(params[:, 1] ** 2)),
        )
    )
    cov = pd.DataFrame(
        rows, columns=["covariate", "n06_comparison", "trazodone", "smd"]
    )
    cov["abs_smd"] = cov.smd.abs()
    assert cov.abs_smd.notna().all()
    cov = cov.sort_values("abs_smd", ascending=False)
    summary = pd.DataFrame(
        [
            {
                "population": n[0],
                "trazodone": n[2],
                "n06_comparison": n[1],
                "variables": len(cov),
                "above_0_10": (cov.abs_smd > 0.1).sum(),
                "largest": cov.abs_smd.max(),
            }
        ]
    )
    return summary, cov.head(12)


def steps(x):
    x = x.set_index("time").sort_index()
    assert np.array_equal(x.index, np.arange(len(x)))
    s = x.survival
    assert s.iloc[0] == 1 and (s.diff().fillna(0) <= 0).all()
    frac = (1 - s / s.shift()).fillna(0)
    use = frac > 0
    at = x.at_risk
    assert at[use].notna().all() and at.dropna().is_monotonic_decreasing
    assert np.allclose(at.dropna(), at.dropna().round())
    implied = frac * at
    err = abs(implied[use] - implied[use].round())
    prev = frac * at.shift()
    previous = abs(prev - prev.round())[use].dropna()
    assert err.max() < 0.0001
    count = implied.fillna(0).round().astype(int)
    risk = at.bfill()
    assert risk.gt(count).all()
    recon = (1 - count / risk).cumprod()
    variance = (count / risk / (risk - count)).cumsum()
    changed = variance.gt(0)
    width = norm.ppf(0.975) * np.sqrt(variance[changed]) / abs(np.log(recon[changed]))
    lo = np.exp(np.log(recon[changed]) * np.exp(width))
    hi = np.exp(np.log(recon[changed]) * np.exp(-width))
    metrics = {
        "start": at.iloc[0],
        "end": at.iloc[-1],
        "steps": int(use.sum()),
        "missing_risk_no_event": int(at.isna().sum()),
        "max_integer_error": err.max(),
        "previous_steps": len(previous),
        "previous_noninteger": int((previous >= 0.0001).sum()),
        "integer_event_sum": count.sum(),
        "max_survival_error": abs(recon - s).max(),
        "max_ci_error": max(
            abs(lo - x.ci_lower[changed]).max(), abs(hi - x.ci_upper[changed]).max()
        ),
    }
    return metrics, count, at


def cox(events, risks):
    # Group contrast in plotted risk sets only. The common factor cancels in the score.
    a, b = events
    x, y = risks

    def objective(loghr):
        r = np.exp(loghr) * x
        return (a - (a + b) * r / (r + y)).sum()

    return np.exp(brentq(objective, -8.0, 8.0))


def audit(table):
    counts = []
    denominators = []
    results = []
    for drug in DRUGS:
        metrics, count, risk = steps(table.loc[table.drug == drug])
        counts.append(count)
        denominators.append(risk)
        results.append({"drug": drug, **metrics})
    assert counts[0].index.equals(counts[1].index)
    end = counts[0].index.max()
    observed = []
    for day in [0, 365, 730, min(1095, end)]:
        row = {"day": day}
        for drug in DRUGS:
            rec = table.loc[(table.drug == drug) & (table.time == day)].iloc[0]
            row[drug + "_pct"] = 100 * (1 - rec.survival)
            row[drug + "_lo"] = 100 * (1 - rec.ci_upper)
            row[drug + "_hi"] = 100 * (1 - rec.ci_lower)
            row[drug + "_at_risk"] = rec.at_risk
        row["difference_pp"] = row["trazodone_pct"] - row["escitalopram_pct"]
        observed.append(row)
    # Where a risk set is missing on a flat day, the other curve can have a drop.
    # Bracket the grouped score by the next and preceding reported risk sets.
    a, b = denominators
    bracket = {
        "end_day": end,
        "missing_A_event_B": int((a.isna() & (counts[1] > 0)).sum()),
        "missing_B_event_A": int((b.isna() & (counts[0] > 0)).sum()),
        "min_hr": cox(counts, (a.ffill(), b.bfill())),
        "max_hr": cox(counts, (a.bfill(), b.ffill())),
    }
    return pd.DataFrame(observed), pd.DataFrame(results), pd.DataFrame([bracket])


def main(folder, write):
    table = tab(source(folder)["Fig6d_trazodone"])
    years, check, cox_model = audit(table)
    for label, frame in [
        ("landmarks", years),
        ("curve_check", check),
        ("aggregate_cox", cox_model),
    ]:
        output(frame, label, write)
    totals, largest = distribution(folder)
    output(totals, "covariates", write)
    output(largest, "imbalances", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    arg = p.parse_args()
    main(arg.folder, arg.write)
