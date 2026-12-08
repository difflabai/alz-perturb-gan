"""Cross-check disease-stage outcomes, trial flow, and source figure calibration."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from lxml import etree
from PIL import Image

from evaluate import PUB, SUPP
from source import PILOT, PREVENT, fetch, read, save, word_tables

ADCS = "PMC3259852.1"


def audit_adcs(cache):
    if cache:
        data = (cache / "adcs.json").read_bytes()
    else:
        with urlopen(
            "https://clinicaltrials.gov/api/v2/studies/NCT00440050", timeout=30
        ) as r:
            data = r.read()
    post = json.loads(data)["resultsSection"]
    assert (
        hashlib.sha256(
            json.dumps(post, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == "0d577a95a49205b4f817ba2894822c95e1ce6942a63776a58bd097976d682ee6"
    )
    article = etree.fromstring(
        fetch(
            ADCS,
            ADCS + ".xml",
            "6103720b5c1171a7c963fb0ec2bc835ecc4e7c2c8c69a5f5c27395b4257d979f",
            cache,
        )
    )
    paragraphs = [
        " ".join("".join(p.itertext()).split()) for p in article.xpath("//body//p")
    ]
    table = []
    # Each primary-report snippet identifies the assignment and magnitude before the registry check.
    for m, (a, p, pval) in zip(
        post["outcomeMeasuresModule"]["outcomeMeasures"],
        [
            (7.98, 8.27, 0.41),
            (2.87, 2.93, 0.68),
            (11.51, 10.43, 0.38),
            (2.93, 5.09, 0.11),
        ],
        strict=True,
    ):
        assert any(str(a) in text and str(p) in text for text in paragraphs)
        ids = {g["id"]: g["title"] for g in m["groups"]}
        v = {
            ids[z["groupId"]]: float(z["value"])
            for z in m["classes"][0]["categories"][0]["measurements"]
        }
        ca = v["Docosahexaenoic Acid (DHA)"]
        cp = v["Placebo"]
        table.append(
            {
                "outcome": m["title"],
                "article_dha": a,
                "article_placebo": p,
                "article_p": pval,
                "registry_dha": ca,
                "registry_placebo": cp,
                "arm_assignment_matches": (ca == a and cp == p),
            }
        )
    return table


def baseline(cache):
    doc = fetch(PREVENT, "mmc1.docx", SUPP, cache)
    selected = {
        "Female",
        "Hispanic",
        "Education <12 years, n (%)",
        "RBANS total scale index, mean (SD)",
    }
    return [
        {"measure": r[0], "completers": r[1], "dropouts": r[2]}
        for r in word_tables(doc)[1]
        if r[0] in selected
    ]


def trial_safety(cache):
    x = etree.fromstring(fetch(PREVENT, PREVENT + ".xml", PUB, cache))
    table = x.xpath("//table-wrap")[1]
    out = []
    for r in table.xpath(".//tr"):
        v = [" ".join("".join(c.itertext()).split()) for c in r]
        if len(v) == 3 and v[0] and v[2].split()[0].isdigit():
            out.append(
                {
                    "outcome": v[0],
                    "dha": int(v[2].split()[0]),
                    "placebo": int(v[1].split()[0]),
                }
            )
    return out


def source_raster(cache):
    data = fetch(
        PILOT,
        "gr2.jpg",
        "24ea52e617b5a57717c7d92fd3050bd8437f93b221b54d180e4a343d6f6f1248",
        cache,
    )
    a = np.array(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    assert a.shape == (409, 763, 3)
    out = []
    grouped = {
        "placebo_negative": 62,
        "placebo_positive": 109,
        "dha_negative": 169,
        "dha_positive": 215,
    }
    for r in read("pilot_points.csv"):
        x = grouped[r["group"]]
        change = float(r["csf_dha_change_ug_ml"])
        # Figure 2a y-axis in the independent publisher raster: 0 at 110.5, 0.15 at 21.5.
        y = round(110.5 - change * 89 / 0.15)
        window = a[y - 2 : y + 3, x - 2 : x + 3]
        dark = window.max(axis=2) < 125
        assert dark.any(), (r, y)
        out.append(
            {
                "group": r["group"],
                "plot_index": r["plot_index"],
                "raster_x": x,
                "raster_y": y,
                "closest_dark_pixel": max(
                    0, float(np.min(np.hypot(*(np.array(np.where(dark)) - 2))))
                ),
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, rows in [
        ("adcs_source_check", audit_adcs(args.cache)),
        ("baseline_retention", baseline(args.cache)),
        ("prevent_safety", trial_safety(args.cache)),
        ("pilot_raster", source_raster(args.cache)),
    ]:
        save(name + ".csv", rows, args.write)
