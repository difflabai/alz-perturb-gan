"""Read marginal adverse-event tables for donepezil titration and escalation."""

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EVENTS = ("Nausea", "Vomiting", "Diarrhea", "Anorexia")
URLS = {
    "label": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/98e451e1-e4d7-4439-a675-c5457ba20975.xml",
    "pivotal-bioc": "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC3068609/unicode",
    "registry": "https://clinicaltrials.gov/api/v2/studies/NCT00478205",
}


def fetch(cache, key, url=None):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / key
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urlopen(
                Request(
                    url or URLS[key],
                    headers={"User-Agent": "donepezil-trial-replay/1.0"},
                ),
                timeout=40,
            ) as r:
                tmp.write_bytes(r.read())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path.read_bytes()


def passages(blob):
    return json.loads(blob)[0]["documents"][0]["passages"]


def rows(node):
    return [
        [
            " ".join("".join(td.itertext()).split())
            for td in tr
            if td.tag.split("}")[-1] in {"th", "td"}
        ]
        for tr in node.findall(".//{*}tr")
    ]


def bioc_table(blob, identity):
    (item,) = (
        p
        for p in passages(blob)
        if p["infons"].get("type") == "table" and p["infons"]["id"] == identity
    )
    return rows(ET.fromstring(item["infons"]["xml"]))


def compatible(n, pct):
    return [i for i in range(n + 1) if (2 * pct - 1) * n <= 200 * i < (2 * pct + 1) * n]


def training(cache):
    label = ET.fromstring(fetch(cache, "label"))
    tables = [rows(t) for t in label.findall(".//{*}table")]
    (table,) = (t for t in tables if any("Six week titration" in row for row in t))
    (header,) = (r for r in table if r and r[0] == "Adverse Reaction")
    totals = [int(re.search(r"n=(\d+)", c)[1]) for c in header[-2:]]
    assert totals == [315, 269]
    high = bioc_table(fetch(cache, "pivotal-bioc"), "T4")
    assert "963" in high[0][1] and "471" in high[0][2]
    records = []
    for event in EVENTS:
        record = {"event": event}
        (row,) = (r for r in table if r and r[0] == event)
        for arm, n, pct in zip(
            ("fast", "slow"), totals, map(int, row[-2:]), strict=True
        ):
            valid = compatible(n, pct)
            estimate = min(valid, key=lambda k: abs(100 * k - n * pct))
            record.update(
                {
                    f"{arm}_n": n,
                    f"{arm}_pct": pct,
                    f"{arm}_low": min(valid),
                    f"{arm}_high": max(valid),
                    f"{arm}_cases": estimate,
                }
            )
        (risk_row,) = (r for r in high if r and r[0] == event)
        record.update(
            direct_n=963,
            direct_cases=int(risk_row[1].split()[0]),
            continued_n=471,
            continued_cases=int(risk_row[2].split()[0]),
        )
        records.append(record)
    return pd.DataFrame(records)


def inputs(row):
    cells = []
    for code, arm in enumerate(("fast", "slow")):
        n, k = int(row[arm + "_n"]), int(row[arm + "_cases"])
        cells.extend([[code, 0]] * (n - k))
        cells.extend([[code, 1]] * k)
    return np.asarray(cells, dtype=np.float64), {
        "event": np.array(row["event"]),
        "counts": np.array(
            [row.fast_n, row.fast_cases, row.slow_n, row.slow_cases], dtype=np.int64
        ),
    }


def save(frame, name, write):
    s = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    p = HERE / (name + ".csv")
    if write:
        p.write_text(s)
    else:
        assert p.read_text() == s, name
