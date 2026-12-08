"""Score the Korean titration forecasts and check independent Japanese efficacy."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from data import EVENTS, HERE, bioc_table, fetch, passages, save
from international import international
from score import effects, score

KOREA = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC6492390/unicode"
JAPAN = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pubmed.cgi/BioC_json/26967222/unicode"
FIGURE = "https://media.springernature.com/full/springer-static/image/art%3A10.1186%2Fs13195-019-0492-1/MediaObjects/13195_2019_492_Fig1_HTML.png"
ARMS = ("intermediate_15", "alternating", "direct")


def counts_and_flow(cache, write):
    blob = fetch(cache, "korea", KOREA)
    table = bioc_table(blob, "Tab2")
    totals = [int(re.search(r"n = (\d+)", h)[1]) for h in table[0][1:4]]
    src = {r[0]: r[1:4] for r in table[1:]}
    records = []

    def append(label, counts, ns):
        for arm, k, n in zip(ARMS, counts, ns, strict=True):
            assert 0 <= k <= n
            records.append({"event": label, "arm": arm, "cases": k, "n": n})

    for term in [*EVENTS, "AE_Total", "AE-GI symptoms", "Dizziness", "Weight loss"]:
        pairs = [re.match(r"(\d+)/(\d+),", text).groups() for text in src[term]]
        assert [int(n) for k, n in pairs] == totals
        append(term, [int(k) for k, n in pairs], totals)
    # Table 2 prints 22/51 and 40.0% for arm 2. The header and 40% imply 22/55.
    assert src["AESI"][1].startswith("22/51, 40.0%")
    composite = [int(cell.split("/")[0]) for cell in src["AESI"]]
    append("Any prespecified adverse event", composite, totals)
    missing = totals[1] - 51
    sensitivity = pd.DataFrame(
        [
            {
                "unknown_events": k,
                "difference": (composite[0] + composite[1] + k)
                / (totals[0] + totals[1])
                - composite[2] / totals[2],
            }
            for k in range(missing + 1)
        ]
    )
    save(sensitivity, "composite_denominator", write)
    stops = [int(cell.split(",")[0]) for cell in src["Dropout d/t AEs"]]
    append("AE discontinuation", stops, totals)
    reasons = []
    for cell, n in zip(
        src["Most common AEs leading to discontinuation"], totals, strict=True
    ):
        pct = float(re.search(r"nausea/vomiting ([.\d]+)%", cell.lower())[1])
        (k,) = (k for k in range(n + 1) if round(100 * k / n, 1) == pct)
        reasons.append(k)
    append("Discontinued due to nausea or vomiting", reasons, totals)
    serious = bioc_table(blob, "Tab4")[1:]
    assert len({r[0] for r in serious}) == len(serious)
    append(
        "Any serious event",
        [sum(r[3] == f"Group {i}" for r in serious) for i in [1, 2, 3]],
        totals,
    )
    # Figure 1 distinguishes randomized, started, evaluated and completed.
    figure = fetch(cache, "flow.png", FIGURE)
    assert (
        hashlib.sha256(figure).hexdigest()
        == "336cddd0941053d2bf14296660d32e0794480a03eb4643e7709e6b51fa738a80"
    )
    randomized, started, complete = [58, 59, 58], [53, 56, 55], [38, 36, 36]
    assert [c + d for c, d in zip(complete, stops, strict=True)] == totals
    append(
        "Did not complete after randomization",
        [n - c for n, c in zip(randomized, complete, strict=True)],
        randomized,
    )
    flow = pd.DataFrame(
        {
            "arm": ARMS,
            "randomized": randomized,
            "started": started,
            "safety": totals,
            "completed": complete,
        }
    )
    save(flow, "trial_flow", write)
    return pd.DataFrame(records), flow


def bounds(counts, flow, write):
    risks = counts.pivot(index="arm", columns="event", values="cases")
    g = flow.set_index("arm").join(risks)
    g["missing"] = g.randomized - g.safety
    g["min_nausea"] = g.Nausea / g.randomized
    g["max_nausea"] = (g.Nausea + g.missing) / g.randomized
    # A person who stopped for nausea or vomiting and did not vomit had nausea.
    forced_overlap = (g["Discontinued due to nausea or vomiting"] - g.Vomiting).clip(
        lower=0
    )
    g["well_completers_low"] = (g.completed - g.Nausea + forced_overlap).clip(lower=0)
    g["well_completers_high"] = g.completed.clip(upper=g.safety - g.Nausea)
    columns = [
        "randomized",
        "safety",
        "completed",
        "missing",
        "min_nausea",
        "max_nausea",
        "well_completers_low",
        "well_completers_high",
    ]
    save(g[columns].reset_index(), "followup_bounds", write)
    pooled = g.loc[["intermediate_15", "alternating"]].sum(numeric_only=True)
    direct = g.loc["direct"]
    contrasts = []
    for name, p in [
        ("intermediate_15", g.loc["intermediate_15"]),
        ("alternating", g.loc["alternating"]),
        ("either_intermediate", pooled),
    ]:
        contrasts.append(
            {
                "strategy": name,
                "nausea_low": p.Nausea / p.randomized
                - (direct.Nausea + direct.missing) / direct.randomized,
                "nausea_high": (p.Nausea + p.missing) / p.randomized
                - direct.Nausea / direct.randomized,
                "finish_without_nausea_low": p.well_completers_low / p.randomized
                - direct.well_completers_high / direct.randomized,
                "finish_without_nausea_high": p.well_completers_high / p.randomized
                - direct.well_completers_low / direct.randomized,
            }
        )
    save(pd.DataFrame(contrasts), "randomized_bounds", write)


def japan(cache, write):
    reg = json.loads(
        fetch(
            cache,
            "jp-registry",
            "https://clinicaltrials.gov/api/v2/studies/NCT01539031",
        )
    )
    p = reg["protocolSection"]
    assert p["designModule"]["enrollmentInfo"]["count"] == 351
    assert p["identificationModule"]["orgStudyIdInfo"]["id"] == "E2020-J081-343"
    (high,) = (
        r
        for r in p["armsInterventionsModule"]["interventions"]
        if "23 mg group" in r["armGroupLabels"]
    )
    assert "Week 1 to 4: Once daily donepezil 5 mg and 10 mg" in high["description"]
    abstract = " ".join(
        next(
            r["text"]
            for r in passages(fetch(cache, "japan", JAPAN))
            if r["infons"].get("type") == "abstract"
        ).split()
    )
    assert "166 and 185 patients were randomized" in abstract
    rows = []
    for name, pattern in [
        (
            "SIB",
            r"by SIB \(least squares mean difference \[LSMD\]: ([.\d-]+); 95% confidence interval \[CI\]: ([.\d-]+), ([.\d-]+); p\s*=\s*([.\d]+)",
        ),
        (
            "CIBIC-plus",
            r"or CIBIC-plus \(LSMD: ([.\d-]+); 95% CI: ([.\d-]+), ([.\d-]+); p\s*=\s*([.\d]+)",
        ),
    ]:
        value, low, high_ci, pval = map(float, re.search(pattern, abstract).groups())
        rows.append(
            {
                "outcome": name,
                "high_randomized": 185,
                "low_randomized": 166,
                "high_minus_continue": value,
                "lower95": low,
                "upper95": high_ci,
                "p": pval,
            }
        )
    save(pd.DataFrame(rows), "japanese_outcomes", write)
    f = pd.read_csv(HERE / "cognitive_forecasts.csv")
    f["observed"] = rows[0]["high_minus_continue"]
    f["absolute_error"] = abs(f.sib_difference - f.observed)
    save(f, "cognitive_errors", write)


def evaluate(cache, write):
    international(cache, write)
    japan(cache, write)
    counts, flow = counts_and_flow(cache, write)
    save(counts, "korean_counts", write)
    observed = effects(counts)
    save(observed, "korean_comparisons", write)
    score(counts[counts.event.isin(EVENTS)], observed, write)
    bounds(counts, flow, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
