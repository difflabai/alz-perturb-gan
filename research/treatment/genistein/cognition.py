"""Check GENIAL's published aggregate plots, counts and public registry outcomes."""

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom, ttest_ind_from_stats


def nums(s):
    return np.array(
        [float(k) for k in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)]
    )


def read(svg):
    marks = []
    tick = []
    for e in ET.fromstring(svg).iter():
        if not e.tag.endswith("}path") or "d" not in e.attrib:
            continue
        x = e.attrib
        if x.get("stroke", "").startswith("rgb(92."):
            z = nums(x["d"]).reshape(-1, 4)
            z = z[np.abs(z[:, 2] - z[:, 0]) > 10]
            if len(z) == 0:
                continue
            h = nums(x["transform"])
            tick.append(
                [h[4], z[:, 1] * h[3] + h[5], float(x["stroke-width"]), z[0, 2] * h[0]]
            )
        if (
            x.get("fill") in ["rgb(0%, 0%, 0%)", "rgb(100%, 0%, 0%)"]
            and x.get("fill-rule") == "nonzero"
            and not x.get("transform")
        ):
            xy = nums(x["d"])
            if len(xy) != 10:
                continue
            a, b = xy[:8].reshape(4, 2).mean(axis=0)
            marks.append(
                [a, b, "treatment" if x["fill"].startswith("rgb(100%") else "placebo"]
            )
    return tick, marks


# Grid ranges read from the marked major ticks of Figures 3 and 4. Figure 4
# x-axis and caption specify different temporal labels. Retain the plotted 12.
AXES = {
    "A": ("MMSE", 17.5, 27.5, 0.692),
    "B": ("Memory Alteration Test", 20.0, 35.0, 0.956),
    "C": ("Clock", 5.0, 10.0, 0.824),
    "D": ("TAVEC direct", 15.0, 30.0, 0.745),
    "E": ("TAVEC delayed", 0.0, 4.0, 0.535),
    "F": ("Barcelona", 10.0, 15.0, 0.999),
    "G": ("Barcelona phonological", 15.0, 35.0, 0.911),
    "H": ("Rey direct", 10.0, 30.0, 0.289),
    "I": ("Rey centile copy", -20.0, 80.0, 0.196),
    "Rey": ("Rey delayed dichotomy", -20.0, 40.0, 0.002),
}

HERE = Path(__file__).resolve().parent
DIGEST = "1cdcdea387a13d6afead035f44b0c7f28bcaccc28ed69de1d0b4c1d548c8ca18"


def publish(tables, write):
    for name, t in tables.items():
        f = HERE / (name + ".csv")
        if write:
            t.to_csv(f, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                t.reset_index(drop=True),
                pd.read_csv(f),
                check_dtype=False,
                rtol=1e-7,
                atol=1e-8,
            )


def plot(path, num):
    page = str(num + 4)
    svg = subprocess.check_output(
        ["pdftocairo", "-f", page, "-l", page, "-svg", str(path), "-"]
    )
    lines, marks = read(svg)
    major = 0.983 if num == 3 else 0.312
    axes = sorted(
        [r for r in lines if abs(r[2] - major) < 1e-6],
        key=lambda r: (round(np.mean(r[1]) / 100), r[0]),
    )
    labels = ["Rey"] if num == 3 else list("ABCDEFGHI")
    assert len(axes) == len(labels)
    rows = []
    for label, (x, z, _, width) in zip(labels, axes, strict=True):
        name, low, high, p = AXES[label]
        majorstep = (high - low) / (len(z) - 1)
        scale = (high - low) / (z[-1] - z[0])
        assert np.allclose(np.diff(z) * scale, majorstep, atol=0.02)
        readings = {
            "figure": num,
            "panel": label,
            "outcome": name,
            "ticks": len(z),
            "tick_low": low,
            "tick_high": high,
            "p_as_printed": p,
        }
        for arm in ["treatment", "placebo"]:
            pts = sorted(
                [
                    (a, b)
                    for a, b, k in marks
                    if k == arm
                    and x <= a <= x + width
                    and min(z) - 12 < b < max(z) + 12
                ]
            )
            assert len(pts) == 2, (name, arm, pts)
            readings[arm + "_pre"] = low + scale * (pts[0][1] - z[0])
            readings[arm + "_end"] = low + scale * (pts[1][1] - z[0])
            readings[arm + "_change"] = readings[arm + "_end"] - readings[arm + "_pre"]
        readings["end_gap"] = readings["treatment_end"] - readings["placebo_end"]
        readings["change_gap"] = (
            readings["treatment_change"] - readings["placebo_change"]
        )
        rows.append(readings)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    c = np.minimum(1.0, np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1)))
    return c[np.argsort(o)]


def brier(a, n, b, m):
    """Paired leave-outs for a binary endpoint. Counts suffice for the error."""
    losses = np.zeros(3)
    for i in (0, 1):
        for j in (0, 1):
            weight = (a if i else n - a) * (b if j else m - b) / (m * n)
            p = (a - i) / (n - 1)
            q = (b - j) / (m - 1)
            common = (a + b - i - j) / (n + m - 2)
            losses += weight * np.array(
                [
                    ((i - p) ** 2 + (j - q) ** 2) / 2,
                    ((i - common) ** 2 + (j - common) ** 2) / 2,
                    (i**2 + j**2) / 2,
                ]
            )
    return losses


def counts(a, n, b, m):
    assert 0 <= a <= n and 0 <= b <= m
    p = fisher_exact([[a, n - a], [b, m - b]]).pvalue
    arm, pooled, zero = brier(a, n, b, m)
    prob = 0.0
    for i in range(max(0, a + b - m), min(a + b, n) + 1):
        x, y, _ = brier(i, n, a + b - i, m)
        if y - x >= pooled - arm - 1e-12:
            prob += hypergeom.pmf(i, n + m, a + b, n)
    return {
        "treated_better": a,
        "treated": n,
        "placebo_better": b,
        "placebo": m,
        "risk_difference": a / n - b / m,
        "fisher_p": p,
        "arm_brier": arm,
        "pooled_brier": pooled,
        "always_zero_brier": zero,
        "gain_p": prob,
    }


def trial():
    # The counts in the text sum to 12 controls. Figure 1 counts 11 completers.
    examples = [
        {"source": "text", **counts(7, 13, 1, 12)},
        {"source": "flow", **counts(7, 13, 1, 11)},
    ]
    sensitivity = []
    for ex in examples:
        for a in (7, 8):
            for b in range(1, 1 + 13 - ex["placebo"] + 1):
                sensitivity.append({"source": ex["source"], **counts(a, 14, b, 13)})
    leave = []
    for ex in examples:
        for which in ("treated", "placebo"):
            for success in (0, 1):
                a = 7 - int(which == "treated") * success
                n = 13 - int(which == "treated")
                b = 1 - int(which == "placebo") * success
                m = ex["placebo"] - int(which == "placebo")
                leave.append(
                    {
                        "source": ex["source"],
                        "arm": which,
                        "removed_improved": success,
                        **counts(a, n, b, m),
                    }
                )
    return {
        "verbal": pd.DataFrame(examples),
        "missing": pd.DataFrame(sensitivity),
        "omissions": pd.DataFrame(leave),
    }


def registry(folder):
    records = []
    for key in ["NCT01982578", "NCT07385937"]:
        x = json.loads((folder / (key + ".json")).read_text())
        p = x["protocolSection"]
        assert p["identificationModule"]["nctId"] == key
        status = p["statusModule"]
        outcome = p["outcomesModule"]["primaryOutcomes"]
        assert len(outcome) == 1
        primary = outcome[0]
        assert ("cerebrospinal" if key.endswith("78") else "iADRS") in str(primary)
        count = p["designModule"]["enrollmentInfo"]
        records.append(
            {
                "record": key,
                "last_update": status["lastUpdatePostDateStruct"]["date"],
                "results_posted": x["hasResults"],
                "enrollment": count["count"],
                "basis": count["type"],
                "endpoint": "CSF amyloid" if key.endswith("78") else "iADRS",
            }
        )
    return pd.DataFrame(records)


def run(folder):
    path = folder / "PMC9635167.1.pdf"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    tables = trial()
    reported = plot(path, 4)
    assert len(reported) == 9
    reported["holm_figure4"] = holm(reported.p_as_printed)
    special = plot(path, 3)
    combined = np.r_[special.p_as_printed.item(), 0.03, reported.p_as_printed.values]
    # Two tests reported significant. Leave the other seven at 1 in the declared family.
    limited = holm(np.r_[combined[:2], np.ones(7)])
    sensitivity = holm(combined)
    adj = pd.DataFrame(
        {
            "comparison": ["Rey delayed", "TAVEC binary"],
            "published": combined[:2],
            "nine_tests": limited[:2],
            "eleven_tests": sensitivity[:2],
        }
    )
    # Unvalidated sum quoted by authors. Do not elicit a variance from an error bar.
    sums = []
    for n in (11, 12):
        for method in ("pooled", "Welch"):
            r = ttest_ind_from_stats(
                -14.83, 24.18, 13, -55.89, 53.28, n, equal_var=method == "pooled"
            )
            sums.append(
                {
                    "assumed_control_n": n,
                    "comparison": method,
                    "t": r.statistic,
                    "p": r.pvalue,
                }
            )
    return {
        **tables,
        "plots": reported,
        "delayed": special,
        "adjustment": adj,
        "registry": registry(folder),
        "sum": pd.DataFrame(sums),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    out = run(args.folder)
    for table in ["plots", "delayed"]:
        print(
            out[table][
                [
                    "outcome",
                    "treatment_change",
                    "placebo_change",
                    "end_gap",
                    "change_gap",
                    "p_as_printed",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
    print(out["verbal"].round(4).to_string(index=False))
    print(out["sum"].round(4).to_string(index=False))
    publish(out, args.write)
