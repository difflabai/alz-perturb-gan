"""Publish the complete listed-drug panel with the same rows offline and online."""

import csv
import io
import math
from html import escape

from charts import read

PEAK = {
    "no peak": "No panel estimate",
    "no level": "No dose in range",
    "one level": "One dose in range",
    "incomplete": "Incomplete data",
    "RNA miss": "Missed at one or both doses",
    "growth warning": "Growth warning",
    "growth missing": "Growth data missing",
    "both clear": "Passed both checks",
}
GROWTH = {"clear": "At least 80%", "warning": "Below 80%", "unknown": "No data"}
ROLES = {"pass": "Pass", "fail": "Miss", "unknown": "No data"}
RANKS = {
    "pg_rank": "ParticleGAN",
    "repeat_rank": "ParticleGAN repeat",
    "neighbors_rank": "Chemical neighbors",
    "pc3_rank": "One other cell type (PC3)",
    "joint_rank": "Two other cell types",
    "state_rank": "CellGemma · measured profile",
    "generated_rank": "CellGemma · generated profile",
    "mean_rank": "Average weights",
    "assay_rank": "Our assay networks",
    "other_rank": "Raw response in other cells",
    "fingerprint_rank": "Chemical structure",
    "simple_rank": "Regression without ParticleGAN",
}
METHOD = {
    "pg_rank": "ParticleGAN",
    "repeat_rank": "ParticleGAN repeat",
    "neighbors_rank": "Three neighbors",
    "pc3_rank": "PC3 transfer",
    "joint_rank": "Joint transfer",
    "state_rank": "CellGemma measured",
    "generated_rank": "CellGemma generated",
    "mean_rank": "Example mean",
    "assay_rank": "Assay networks",
    "other_rank": "Other cells",
    "fingerprint_rank": "Fingerprint",
    "simple_rank": "Regression without ParticleGAN",
}
MEASURES = {
    "target_call": "Main test",
    "lower_call": "Lower dose",
    "early_call": "Earlier",
}


def listed():
    rows = sorted(
        (r for r in read("repurpose/assays.csv") if r["role"] == "listed"),
        key=lambda a: int(a["pg_rank"]),
    )
    scores = [r for r in read("repurpose/rankings.csv") if r["role"] == "listed"]
    by_key = {r["key"]: r for r in rows}
    if len(scores) != len(by_key) or {r["key"] for r in scores} != by_key.keys():
        raise ValueError("Ranked medicines differ from the listed panel")
    for field in RANKS:
        method = METHOD[field]
        if any(not math.isfinite(float(r[method])) for r in scores):
            raise ValueError(f"Missing score for {method}")
        ordered = sorted(scores, key=lambda r: (-float(r[method]), r["key"]))
        for rank, score in enumerate(ordered, start=1):
            row = by_key[score["key"]]
            if row.setdefault(field, str(rank)) != str(rank):
                raise ValueError(f"Inconsistent rank for {method}")
    if len({r["key"] for r in rows}) != len(rows) or any(
        not r["listing"] for r in rows
    ):
        raise ValueError("Nonunique or missing product")
    return rows


def export(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    keys = [
        "key",
        "name",
        "listing",
        *RANKS,
        "threshold",
        "target",
        "target_call",
        "lower",
        "lower_call",
        "early",
        "early_call",
        "unbound",
        "high_pert_dose",
        "high_score",
        "low_pert_dose",
        "low_score",
        "pair",
        "pair_growth",
        "exposure",
        "growth_10",
        "panel_10",
        "a549_10",
    ]
    writer.writerow(keys)
    for r in rows:
        writer.writerow([r[k] for k in keys])
    return out.getvalue()


def row(r):
    ranks = " ".join(str(int(r[k])) for k in RANKS)
    places = escape(r["listing"].replace("|", " · "))
    name = escape(r["name"][:1].upper() + r["name"][1:])
    readings = "".join(
        f'<td data-label="{label}" class="call-{r[k]}">{ROLES[r[k]]}</td>'
        for k, label in MEASURES.items()
    )
    return (
        f'<tr id="drug-{escape(r["key"])}" data-ranks="{ranks}" '
        f'data-dose="{r["two_doses"]}" data-peak="{r["pair"]}">'
        f'<th scope="row"><span class="ordinal">{r["pg_rank"]}</span> '
        f'<span class="drug">{name}</span> <small>{places}</small></th>'
        f'{readings}<td data-label="Cell growth" class="call-{r["growth_10"]}">'
        f'{GROWTH[r["growth_10"]]}</td><td data-label="Within peak">{PEAK[r["exposure"]]}</td></tr>'
    )


def panel(rows, url):
    choices = "".join(
        f'<option value="{i}">{label}</option>'
        for i, label in enumerate(RANKS.values())
    )
    return f"""
<section id="medicines" class="wrap medicines" aria-labelledby="browse-title">
  <h2 id="browse-title">Look up a medicine</h2>
  <p>Compare each model’s picks with the measurements. A pass means we saw the RNA change we looked for. Patient benefit remains unknown.</p>
  <details id="panel"><summary>Explore all {len(rows)} listed medicines</summary>
    <div class="filters" hidden>
      <label>Medicine name<input type="search" id="query" autocomplete="off" placeholder="Search all {len(rows)} names"></label>
      <label>Rank by<select id="ranking">{choices}</select></label>
      <label>Show<select id="subset">
        <option value="ten">First ten picks</option>
        <option value="all">All medicines</option>
        <option value="main">Passed the main test</option>
        <option value="growth">Main pass + growth ≥80%</option>
        <option value="dose">Passed at both doses</option>
        <option value="peak">Two RNA passes within peak</option>
      </select></label>
      <button id="reset-panel" type="button">Reset</button>
    </div>
    <p id="selection" role="status">All {len(rows)} ingredients in ParticleGAN rank order.</p>
    <details class="key">
      <summary>How to read the tests</summary>
      <p><strong>Main test</strong> at 10 µM after 24 hours. <strong>Lower dose</strong> at 1–1.2 µM after 24 hours. <strong>Earlier</strong> at 10 µM after six hours.</p>
      <p><strong>Cell growth</strong> compares treated cells with controls in a separate cancer cell screen near 10 µM. We flag growth below 80% in the median cell line or, for COPD, in A549 lung cells. Higher growth cannot establish safety.</p>
      <p><strong>Within peak</strong> checks two concentrations against a common dataset of free drug levels in blood. If both pass on RNA we also check growth. Tissue exposure can differ. “No panel estimate” means this dataset lacks a value. Individual labels may have more information.</p>
      <p>We matched single-ingredient products in Canada and the US. Availability and formulation can vary.</p>
    </details>
    <div class="panel-scroll" tabindex="0" role="region" aria-label="Medicine results">
      <table id="drug-data">
        <caption>Product listings · CA for Canada, US for United States</caption>
        <thead><tr><th scope="col">Rank and medicine</th><th scope="col">Main test</th><th scope="col">Lower dose</th><th scope="col">Earlier</th><th scope="col">Cell growth</th><th scope="col">Within peak</th></tr></thead>
        <tbody>{"".join(row(r) for r in rows)}</tbody>
      </table>
    </div>
    <p class="downloads"><a href="medicines.csv" download>Download all {len(rows)} results (CSV)</a> · <a href="{url}/blob/main/research/treatment/repurpose/products.csv">Product IDs and routes</a> · <a href="{url}/blob/main/research/treatment/repurpose/PROTOCOL.md">How we scored each drug</a></p>
  </details>
</section>"""
