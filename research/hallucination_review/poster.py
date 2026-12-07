"""Recover week-16 relapse curves and verify the authors' Alzheimer subgroup counts."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent
URL = "https://acadia.com/en-us/pdf/healthcare-professionals/scientific-publications/congress-materials/2022_AAIC_Cummings_HARMONY_ADP_ES_Pos.pdf"
SHA = "0dae59b42279634d9312142b099cc0fb4b859318563caebd7a9873c17012a879"


def extract(raw):
    assert hashlib.sha256(raw).hexdigest() == SHA
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        assert len(doc) == 1
        page = doc[0]
        words = " ".join(page.get_text().split())
        for phrase in ("6/57 (10.5%)", "14/59 (23.7%)", "0.179", "1.214"):
            assert phrase in words, phrase
        paths = page.get_drawings()
    y_ticks = sorted(
        p["rect"].y0
        for p in paths
        if 4107 < p["rect"].x0 < 4109
        and 1620 < p["rect"].y0 < 2140
        and 11 < p["rect"].width < 12
        and p["rect"].height == 0
    )
    x_ticks = sorted(
        p["rect"].x0
        for p in paths
        if 4140 < p["rect"].x0 < 5030
        and 2198 < p["rect"].y0 < 2201
        and 11 < p["rect"].height < 12
        and p["rect"].width == 0
    )
    ticks = [0, 1, 2, 4, 8, 12, 18, 26]
    assert len(y_ticks) == 6 and len(x_ticks) == len(ticks)
    x16 = float(np.interp(16, ticks, x_ticks))
    graphs = [
        p
        for p in paths
        if 4149 < p["rect"].x0 < 4151
        and 1629 < p["rect"].y0 < 1632
        and p["rect"].width > 900
        and len(p["items"]) > 8
    ]
    assert len(graphs) == 2
    result = {}
    for path in graphs:
        arm = "continue" if path["color"][2] - path["color"][0] > 0.2 else "withdraw"
        steps = [
            item
            for item in path["items"]
            if item[0] == "l"
            and abs(item[1].x - item[2].x) < 0.01
            and item[2].y > item[1].y
        ]
        counted, total = (6, 57) if arm == "continue" else (14, 59)
        assert len(steps) == counted
        times = []
        ris = []
        for _, point, end in steps:
            times.append(float(np.interp(point.x, x_ticks, ticks)))
            ris.append(float((end.y - y_ticks[0]) / (y_ticks[-1] - y_ticks[0])))
        assert times == sorted(times) and ris == sorted(ris)
        early = [i for i, s in enumerate(steps) if s[1].x <= x16]
        result[arm] = {
            "any_relapse": counted,
            "assessed": total,
            "event_weeks": times,
            "cumulative_risk": ris,
            "km_risk_16": ris[early[-1]],
            "km_risk_26": ris[-1],
            "restricted_relapse_free_weeks_16": 16
            - sum((16 - times[i]) * (ris[i] - (ris[i - 1] if i else 0)) for i in early),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.pdf:
        raw = args.pdf.read_bytes()
    else:
        request = Request(
            URL,
            headers={
                "User-Agent": "DiffLab research verification/1.0",
                "Accept": "application/pdf",
            },
        )
        with urlopen(request, timeout=30) as r:
            raw = r.read()
    result = json.dumps(extract(raw), sort_keys=True, indent=2) + "\n"
    dest = ROOT / "harmony.json"
    if args.write:
        dest.write_text(result)
    else:
        assert dest.read_text() == result
    print(
        "Verified the HARMONY Alzheimer event counts, survival steps and 16-week areas."
    )
