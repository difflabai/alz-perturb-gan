"""Read genotype-specific ARIA-E risks and verify clinically relevant trial denominators."""

import argparse
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from statsmodels.stats.proportion import confint_proportions_2indep

from sources import HERE, source, table


def trial_paper(cache):
    html = BeautifulSoup(source(cache, "jama.html").read_bytes(), "html.parser")
    rows = [" ".join(tr.stripped_strings) for tr in html.select("tr")]
    for required in [
        "−0.67 (−0.92 to −0.43)",
        "−0.70 (−0.95 to −0.45)",
        "2.92 (1.51 to 4.33)",
        "n = 794 n = 598 n = 838 n = 672",
    ]:
        assert any(required in " ".join(row.split()) for row in rows)
    pattern = r"(\d+)/(\d+)"
    output = []
    for key in ("Noncarrier", "Heterozygous carrier", "Homozygous carrier"):
        (row,) = [r for r in rows if r.startswith(key)]
        active, placebo = re.findall(pattern, row)
        output.append((*map(int, active), *map(int, placebo)))
    return output


def lecanemab_slide(cache):
    raw = subprocess.check_output(
        [
            "pdftotext",
            "-layout",
            "-f",
            "37",
            "-l",
            "37",
            str(source(cache, "leq-fda.pdf")),
            "-",
        ],
        text=True,
    )
    totals = list(map(int, re.findall(r"[nN]=(\d+)", raw)))
    events = list(
        map(int, re.findall(r"(\d+)\s*\(", re.search(r"ARIA-E\s+[^\n]+", raw)[0]))
    )
    return [(events[i + 1], totals[i + 1], events[i], totals[i]) for i in (0, 2, 4)]


def summaries(cache):
    rows = []
    for trial, counts, label in [
        ("lecanemab", lecanemab_slide(cache), "leq-label.xml"),
        ("donanemab", trial_paper(cache), "dona-label.xml"),
    ]:
        doc = ElementTree.parse(source(cache, label))
        text = " ".join(" ".join(doc.getroot().itertext()).split())
        pat = r"symptomatic ARIA-E occurred in (\d+)% of ApoE ε4 homozygotes compared (?:to|with) (\d+)% of heterozygotes and (\d+)% (?:of )?noncarriers"
        matches = re.search(pat, text)
        assert matches
        symptoms = list(map(int, matches.groups()))[::-1]
        for copies, (a, n, b, m) in enumerate(counts):
            lo, hi = confint_proportions_2indep(
                a, n, b, m, method="newcomb", compare="diff"
            )
            rows.append(
                (trial, copies, a, n, b, m, a / n - b / m, lo, hi, symptoms[copies])
            )
    return pd.DataFrame(
        rows,
        columns=[
            "trial",
            "copies",
            "active_events",
            "active_n",
            "placebo_events",
            "placebo_n",
            "excess_ARIA_E",
            "lower",
            "upper",
            "symptomatic_ARIA_E_percent_active",
        ],
    )


def target_figure(cache):
    # Independent reading of sponsor figure 6.8. The axis shows percent slowing,
    # whereas the scores and uncertainty calculations use signed point differences.
    from io import BytesIO

    from PIL import Image

    raw = subprocess.check_output(
        [
            "pdftoppm",
            "-f",
            "66",
            "-l",
            "66",
            "-singlefile",
            "-png",
            "-scale-to",
            "1350",
            str(source(cache, "dona-fda.pdf")),
        ]
    )
    im = np.asarray(Image.open(BytesIO(raw)).convert("L"))
    out = []
    d = (
        pd.read_csv(HERE / "donanemab.csv")
        .query("endpoint == 'CDR-SB'")
        .set_index("copies")
    )
    for g, y in enumerate([408, 426, 444]):
        window = im[y - 4 : y + 5, 686:765] < 75
        # Point marker spans at least six dark rows. Endcaps are shorter.
        cols = np.flatnonzero(window.sum(axis=0) >= 6) + 686
        # Select the compact central marker, omitting the isolated thin endcaps.
        clusters = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
        points = max(clusters, key=len)
        pct = (points.mean() - 680.5) / 1.265
        assert abs(pct - d.loc[g, "percent_slowing"]) < 1.1
        out.append((g, pct, d.loc[g, "percent_slowing"]))
    source(cache, "dona-review.pdf")
    return pd.DataFrame(
        out, columns=["copies", "raster_percent_slowing", "reported_percent_slowing"]
    )


def european_results(cache):
    out = []
    for trial, name, rows in [
        (
            "lecanemab",
            "leq-eu.pdf",
            [("CDR-SB", -0.535, -0.778, -0.293), ("ADCS-MCI-ADL", 1.936, 1.029, 2.844)],
        ),
        (
            "donanemab",
            "dona-eu.pdf",
            [
                ("CDR-SB", -0.69, -0.95, -0.43),
                ("iADRS", 2.65, 1.04, 4.26),
                ("ADCS-iADL", 1.46, 0.50, 2.42),
            ],
        ),
    ]:
        text = subprocess.check_output(
            ["pdftotext", "-layout", str(source(cache, name)), "-"], text=True
        )
        for endpoint, est, low, high in rows:
            decimals = 3 if trial == "lecanemab" else 2
            pattern = rf"{est:.{decimals}f}\s*\(\s*{low:.{decimals}f},\s*{high:.{decimals}f}\s*\)"
            assert re.search(pattern, text)
            out.append((trial, endpoint, est, low, high))
    return pd.DataFrame(
        out, columns=["trial", "endpoint", "active_minus_placebo", "lower", "upper"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    table(summaries(args.cache), "safety.csv", args.write)
    table(target_figure(args.cache), "target_plot_check.csv", args.write)
    table(european_results(args.cache), "eu_indicated_population.csv", args.write)
