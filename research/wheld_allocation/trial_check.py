"""Check participant counts and explicit baseline means against the journal tables."""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from measure import outcomes
from wheld_data import save

URL = "https://journals.plos.org/plosmedicine/article/file?id=10.1371/journal.pmed.1002500&type=manuscript"
SHA = "72529eb45b7d0621e6903a29813ccba6251b8b32b57edd1ae9167c166a81c934"


def evidence(cache, write):
    path = cache / "wheld.xml"
    if not path.exists():
        with urlopen(URL, timeout=45) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Journal source changed")
        path.write_bytes(data)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    tb = ET.fromstring(raw).find(".//table-wrap[@id='pmed.1002500.t001']")
    table = {}
    for row in tb.findall(".//tr"):
        cells = [" ".join("".join(c.itertext()).split()) for c in row]
        if len(cells) == 5:
            table[cells[0]] = [float(v.split()[0]) for v in cells[1:]]
    d = outcomes(cache)
    rows = []
    for arm, g in d.groupby("arm"):
        complete = g[g.FAST_1.notna()]
        for period, frame, col, offset in [
            ("baseline", g, "FAST_0", 0),
            ("followup_FAST", complete, "FAST_1", 2),
        ]:
            for measure, value in [
                ("Total population", len(frame)),
                ("Mild dementia or less", (frame[col] <= 4).sum()),
                ("Moderate dementia", (frame[col] == 5).sum()),
                ("Moderately severe dementia", (frame[col] == 6).sum()),
                ("Severe dementia", (frame[col] == 7).sum()),
            ]:
                reported = table[measure][arm + offset]
                assert value == reported
                rows.append(
                    {
                        "arm": arm,
                        "sample": period,
                        "measure": measure,
                        "public": value,
                        "article": reported,
                    }
                )
        for label, col in [
            ("DEMQOL-Proxy score", "DEMQOL_proxy_0"),
            ("CMAI", "CMAI_items_0"),
        ]:
            rows.append(
                {
                    "arm": arm,
                    "sample": "baseline",
                    "measure": label,
                    "public": g[col].mean(),
                    "article": table[label][arm],
                }
            )
    save(pd.DataFrame(rows), "journal_comparison.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evidence(a.cache, a.write)
