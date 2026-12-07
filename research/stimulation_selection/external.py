"""Read the independent MCI and mild AD trial tables and check their contrasts."""

import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy import stats


def rows(path, table_id):
    table = ElementTree.parse(path).find(f".//table-wrap[@id='{table_id}']")
    return [
        [" ".join("".join(cell.itertext()).split()) for cell in tr]
        for tr in table.iter("tr")
    ]


def compare(mci, mild_ad):
    arms = rows(mci, "Tab3")[1:5]
    if [row[1] for row in arms] != ["tDCS + CT", "tDCS", "Sham + CT", "Sham"]:
        raise ValueError("Unexpected MCI treatment arm order")
    sizes = [
        int(n) for n in re.findall(r"n\s*=\s*(\d+)", " ".join(rows(mci, "Tab1")[0]))
    ]
    if sizes != [11, 11, 10, 9]:
        raise ValueError("Unexpected MCI arm counts")
    m = np.array([[float(c.split()[0]) for c in row[2:5]] for row in arms])
    d = m[:, 1:] - m[:, [0]]
    with_practice = d[0] - d[2]
    without_practice = d[1] - d[3]
    # Unadjusted follow-up comparison between randomized trained groups.
    av, bv = [
        float(arms[i][4].split("(")[1][:-1]) ** 2 / n for i, n in [(0, 11), (2, 9)]
    ]
    df = (av + bv) ** 2 / (av**2 / 10 + bv**2 / 8)
    half = stats.t.ppf(0.975, df) * np.sqrt(av + bv)
    endpoint = m[0, -1] - m[2, -1]
    korean = {r[0]: r for r in rows(mild_ad, "T2") if r}
    diffs = {}
    for metric in ("K-MMSE", "K-IADL"):
        row = korean[metric]
        diffs[metric] = round(
            float(row[3].replace("−", "-")) - float(row[6].replace("−", "-")), 3
        )
    ae = {r[0]: r[1:3] for r in rows(mild_ad, "T3") if r and r[0].startswith("Any")}
    return {
        "MCI_change_difference_with_training": with_practice.round(2).tolist(),
        "MCI_change_difference_without_training": without_practice.round(2).tolist(),
        "MCI_difference_of_differences": (with_practice - without_practice)
        .round(2)
        .tolist(),
        "MCI_followup_unadjusted_with_training": [
            round(endpoint, 2),
            round(endpoint - half, 2),
            round(endpoint + half, 2),
        ],
        "Korean_change_differences": diffs,
        "Korean_published_events": ae,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mci", type=Path)
    p.add_argument("mild_ad", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    file = Path(__file__).with_name("external.json")
    out = json.dumps(compare(args.mci, args.mild_ad), indent=2, allow_nan=False) + "\n"
    if args.write:
        file.write_text(out)
    elif file.read_text() != out:
        raise ValueError("Source trial tables differ from the archived results")
    print(out, end="")
