"""Check source table values in the PDF and independently replay compound holdouts."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from source import FEATURES, HERE, read, source


def original(cache):
    cache.mkdir(parents=True, exist_ok=True)
    pdf = cache / "bassil_supp.pdf"
    if not pdf.exists():
        url = "https://pmc-oa-opendata.s3.amazonaws.com/PMC8410795.1/41467_2021_25344_MOESM1_ESM.pdf"
        with urlopen(url, timeout=45) as response:
            payload = response.read()
        assert (
            hashlib.sha256(payload).hexdigest()
            == "e6365af1feeb6c029d45604d35a86043737df0f63f92421b53d3094d4cb7a3fe"
        )
        pdf.write_bytes(payload)
    assert (
        hashlib.sha256(pdf.read_bytes()).hexdigest()
        == "e6365af1feeb6c029d45604d35a86043737df0f63f92421b53d3094d4cb7a3fe"
    )
    raw = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "21", "-l", "26", str(pdf), "-"], text=True
    )
    two, three = raw.split("Supplementary Table 3.")
    for group, chunk, cols in [
        (
            "double",
            two.split("Supplementary Table 2.")[1],
            ["map2", "cux2", "synapses", "b3t"],
        ),
        ("triple", three, ["map2", "synapses", "b3t"]),
    ]:
        rows = read().query("culture==@group").reset_index(drop=True)
        i = 0
        for line in chunk.splitlines():
            if "%" not in line:
                continue
            values = re.search(
                rf"(?<!\S)(\d+(?:\.\d+)?)((?:\s+-?\d+%?){{{len(cols)}}})\s*$", line
            )
            if not values:
                continue
            line_start = line[: values.start()]
            name = re.match(r"^\s*(.*?)\s+(Yes|No)\s*$", line_start)
            if name:
                assert (
                    rows.chemical[i]
                    .replace(" ", "")
                    .startswith(name[1].replace(" ", ""))
                )
            np.testing.assert_array_equal(
                [float(values[1]), *map(float, re.findall(r"-?\d+", values[2]))],
                rows.loc[i, ["dose_uM", *cols]].to_numpy(dtype=float),
            )
            i += 1
        assert i == len(rows)
    print("Verified all 175 source rows against the original tables.")


def replay():
    src = source()
    pred = pd.read_csv(HERE / "forecasts.csv", keep_default_na=False).query(
        "method=='particlegan' and setting=='primary' and seed=='both' and step==3000 and mass==.05"
    )
    assert len(pred) == len(src) == 38
    identical = 0
    for fold in range(4):
        test = src[src.fold == fold]
        calc = []
        for seed in (22, 251):
            with (
                np.load(HERE / "weights" / f"{fold}-primary-{seed}.npz") as a,
                np.load(HERE / "weights" / f"{fold}-challenger-{seed}.npz") as b,
            ):
                assert set(a["chemicals"]).isdisjoint(test.chemical) and set(
                    a["chemicals"]
                ) <= set(src.chemical)
                identical += all(np.array_equal(a[k], b[k]) for k in a) and set(
                    a
                ) == set(b)
                z = (test[FEATURES].to_numpy() - a["mean"][:-1]) / a["sd"][:-1]
                pair = a["draws_3000"].astype(float)
                distances = cdist(z, pair[:, :-1], metric="sqeuclidean")
                nd = round(0.05 * len(pair))
                estimates = []
                for row in distances:
                    order = np.argsort(row, kind="stable")
                    cut = row[order[nd - 1]]
                    below = row < cut
                    tied = row == cut
                    total = (
                        pair[below, -1].sum()
                        + (nd - below.sum()) * pair[tied, -1].mean()
                    )
                    estimates.append(total / nd * a["sd"][-1] + a["mean"][-1])
                calc.append(estimates)
        result = pred[pred.fold == fold].set_index(["chemical", "dose_uM"])
        saved = result.reindex(
            pd.MultiIndex.from_frame(test[["chemical", "dose_uM"]])
        ).forecast.to_numpy()
        np.testing.assert_allclose(np.mean(calc, axis=0), saved, atol=1e-8, rtol=0)
    print(
        f"Verified all 38 final predictions. {identical}/8 setting pairs have identical archived arrays."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    original(a.cache)
    replay()
