"""Check eligibility effects, randomized shingles outcomes and the two pending trials."""

import argparse
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

from england import SHA as EN_SHA
from england import URL as EN_URL
from scipy.stats import norm
from wales import source

from model import save


def fetch(url, path):
    if not path.exists():
        request = Request(url, headers={"User-Agent": "research-reproduction/1.0"})
        with urlopen(request, timeout=40) as response:
            path.write_bytes(response.read())
    return path


def clean(txt):
    return " ".join(txt.replace("−", "-").replace("–", "-").split())


def evidence(folder):
    texts = {}
    for name, pmc, sha in [
        (
            "wales",
            "PMC12058522",
            "3b4a4b96bc5256166f9a91fd1d2f141c8e8576727593b34c480bdd30e793c020",
        ),
        (
            "canada",
            "PMC13101831",
            "12ebad61290f012cbef7300e328a941b4560617d7b482cc65510618ae132de17",
        ),
    ]:
        path = source(
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.xml",
            sha,
            folder / (name + ".xml"),
        )
        texts[name] = clean("".join(ET.parse(path).getroot().itertext()))
    au = fetch(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=40267506&retmode=xml",
        folder / "australia.xml",
    )
    texts["australia"] = clean("".join(ET.parse(au).getroot().itertext()))
    eng = source(EN_URL, EN_SHA, folder / "england.pdf")
    texts["england"] = clean(
        subprocess.check_output(["pdftotext", "-layout", str(eng), "-"], text=True)
    ).replace("- ", "-")
    checks = {
        "wales": [
            "from 0.01% to 47.2%",
            "1.3 (95% CI = 0.2-2.7",
            "3.5 (95% CI = 0.6-7.1",
            "20.0% (95% CI = 6.5-33.4",
        ],
        "australia": [
            "16.4 percentage points (95% CI, 13.2-19.5",
            "1.8 percentage points (95% CI, 0.4-3.3",
        ],
        "canada": [
            "27.4 (95% CI: 0.0 - 54.7",
            "13.9 (95% CI: -5.8 - 33.6",
            "2.0 (95% CI: 0.4 - 3.5",
            "2.0 (95% CI: 0.2 - 3.8",
        ],
        "england": [
            "-0.06 percentage points, 95% CI -0.40 to 0.27",
            "-0.153 to -0.079",
            "6,340,214",
            "-0.15 percentage points, 95% CI -0.59 to 0.29",
        ],
    }
    for name, checks_for_source in checks.items():
        for bit in checks_for_source:
            assert bit in texts[name], (name, bit)
    params = {}
    for region, arr, ci, uptake in [
        ("Wales", 1.3, [0.2, 2.7], 47.2),
        ("Australia", 1.8, [0.4, 3.3], 16.4),
        ("Ontario_1946", 2, [0.4, 3.5], 27.4),
        ("Ontario_1945", 2, [0.2, 3.8], 13.9),
    ]:
        complier = 100 * arr / uptake
        params[region] = {
            "policy_reduction_pp": arr,
            "policy_ci": ci,
            "uptake_increase_pp": uptake,
            "raw_wald_reduction_pp": complier,
            "minimum_untreated_complier_risk_percent_at_20pct_relative_efficacy": complier
            / 0.2,
        }
    return {
        "natural_experiments": params,
        "england_signed_itt_pp": {
            "dementia": [-0.06, -0.4, 0.27],
            "shingles": [-0.12, -0.153, -0.079],
        },
    }


def study(n, folder):
    return json.loads(
        fetch(
            "https://clinicaltrials.gov/api/v2/studies/" + n, folder / (n + ".json")
        ).read_text()
    )


def trials(folder):
    d = study("NCT01165229", folder)["resultsSection"]
    outcome = d["outcomeMeasuresModule"]["outcomeMeasures"][0]
    assert "Episodes of Herpes Zoster" in outcome["title"]
    ns = [int(outcome["denoms"][0]["counts"][i]["value"]) for i in (2, 5)]
    ev = [
        int(outcome["classes"][0]["categories"][0]["measurements"][i]["value"])
        for i in (2, 5)
    ]
    assert ev == [23, 223] and ns == [6541, 6622]
    harms = [
        [g["seriousNumAffected"], g["seriousNumAtRisk"]]
        for g in d["adverseEventsModule"]["eventGroups"]
    ]
    result = {
        "ZOE70": {
            "confirmed_shingles": ev,
            "two_dose_efficacy_denominators": ns,
            "serious_events": harms,
            "absolute_fewer_shingles_per_1000": 1000 * (ev[1] / ns[1] - ev[0] / ns[0]),
        }
    }
    for n, allocation in [("NCT07502560", 0.75), ("NCT07485283", 0.5)]:
        raw = study(n, folder)
        p = raw["protocolSection"]
        design = p["designModule"]
        primary = [
            o
            for o in p["outcomesModule"]["primaryOutcomes"]
            if "dementia" in o["measure"].lower()
        ]
        assert len(primary) == 1 and design["designInfo"]["allocation"] == "RANDOMIZED"
        # Target events are illustrative under PH, two-sided alpha .05, 90% power.
        events = {
            str(hr): math.ceil(
                (norm.ppf(0.975) + norm.ppf(0.9)) ** 2
                / (allocation * (1 - allocation) * math.log(hr) ** 2)
            )
            for hr in (0.8, 0.9)
        }
        result[n] = {
            "status": p["statusModule"]["overallStatus"],
            "record_posted": p["statusModule"]["lastUpdatePostDateStruct"]["date"],
            "has_results": raw["hasResults"],
            "enrollment": design["enrollmentInfo"],
            "primary": primary[0],
            "primary_completion": p["statusModule"]["primaryCompletionDateStruct"],
            "minimum_age": p["eligibilityModule"]["minimumAge"],
            "arms": [g["label"] for g in p["armsInterventionsModule"]["armGroups"]],
            "allocation_active": allocation,
            "illustrative_events_by_hr": events,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = a.cache or Path(tmp)
        save("evidence.json", evidence(path), a.write)
        save("trials.json", trials(path), a.write)
    print(
        "Verified international eligibility evidence, randomized shingles protection and trial records"
    )
