"""Independently verify the source articles, four-arm contrasts and model readouts."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import t, ttest_ind_from_stats
from source import ROOT

ASSETS = {
    "factorial.xml": ("PMC12504051", "PMC12504051.1.xml"),
    "s4.pdf": ("PMC12504051", "ALZ-21-e70704-s004.pdf"),
    "pet.xml": ("PMC12284729", "PMC12284729.1.xml"),
}


def originals(cache):
    for key, (article, file) in ASSETS.items():
        path = cache / key
        if not path.exists():
            with urlopen(
                f"https://pmc-oa-opendata.s3.amazonaws.com/{article}.1/{file}",
                timeout=30,
            ) as reply:
                path.write_bytes(reply.read())
    xml = ET.parse(cache / "factorial.xml")
    rows = xml.find(".//table-wrap[@id='alz70704-tbl-0004']").findall(".//tr")
    for i, prefixes in (
        (1, ["0.10", "−0.08"]),
        (2, ["0.39", "2.56"]),
        (3, ["0.52", "1.15"]),
    ):
        for cell, prefix in zip(list(rows[i])[1:3], prefixes, strict=True):
            assert "".join(cell.itertext()).strip().startswith(prefix)
    assert (
        hashlib.sha256((cache / "s4.pdf").read_bytes()).hexdigest()
        == "6bbce1ce31f363c8caf5175b7961bf8291dec8bd8526c83858a52fd8d6059e14"
    )
    page = subprocess.check_output(
        ["pdftotext", "-f", "3", "-l", "3", "-layout", str(cache / "s4.pdf"), "-"],
        text=True,
    )
    normalized = " ".join(page.split())
    assert all(
        v in normalized
        for v in ("0.11 (-0.09, 0.31)", "0.08 (-0.11, 0.27)", "-0.18 (-0.41, 0.05)")
    )
    pet = " ".join(" ".join(ET.parse(cache / "pet.xml").getroot().itertext()).split())
    assert (
        "n = 7" in pet
        and "n = 9" in pet
        and "hippocampus" in pet
        and "Cartridge Pump System" in pet
    )


def audit():
    def load(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    results = load("results")
    for key, record in load("available").items():
        both = load("reserved")[key]["arms"]["both"]
        candidate = record["arms"]["insulin"]
        means = [v["mean"] for v in (both, candidate)]
        sds = [v["sd"] for v in (both, candidate)]
        ns = [v["n"] for v in (both, candidate)]
        test = ttest_ind_from_stats(
            means[0], sds[0], ns[0], means[1], sds[1], ns[1], equal_var=False
        )
        observed = results["native_scale_contrasts"][key]["add_empa_to_insulin"]
        np.testing.assert_allclose(
            test.pvalue,
            2 * t.sf(abs(observed["estimate"]) / observed["se"], observed["df"]),
        )
        point = observed["estimate"]
        stored = load("interpretation")["participant_missingness"][key]
        for effect, missing in stored[
            "missing_insulin_mean_for_both_minus_insulin"
        ].items():
            filled = (
                candidate["n"] * candidate["mean"] + missing * stored["insulin_missing"]
            ) / stored["randomized_insulin"]
            np.testing.assert_allclose(both["mean"] - filled, float(effect), atol=1e-12)
        np.testing.assert_allclose(point, means[0] - means[1])
    available = load("available")
    forecasts = load("forecasts")
    for key, r in available.items():
        arms = r["arms"]
        p, a, b = (arms[i]["mean"] for i in ("placebo", "insulin", "empa"))
        deltas = r["sign"] * np.array([a - p, b - p])
        g = int(all(deltas > 0))
        s = max(sum(abs(deltas)), arms["placebo"]["sd"] / np.sqrt(arms["placebo"]["n"]))
        for variant in ("primary", "challenger"):
            per_seed = []
            for seed in (22, 251):
                with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as z:
                    per_seed.append(
                        z["draws"][g].mean(dtype=np.float64) * float(z["scale"])
                        + float(z["center"])
                    )
            np.testing.assert_allclose(
                a + b - p + r["sign"] * s * np.mean(per_seed),
                forecasts[key][variant + "_3000"],
            )
    assert (
        not results["advances"]
        and min(results["mean_error"], key=results["mean_error"].get) == "best_single"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        originals(a.cache or Path(tmp))
    audit()
    print(
        "Verified published supplement, trial tables, PET, missingness thresholds and archived model outputs"
    )
