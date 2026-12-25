"""Replay the local round and render the common DiffLab research report."""

import argparse
import hashlib
import json
import os
import subprocess
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from string import Template
from xml.etree import ElementTree as ET

import evidence_page
import observations
import simulation_page
from charts import Chart
from treatment.current_v17 import target_forecast_chart
from treatment.current_v17 import matched_reports_chart
from treatment.current_v17 import diabetes_choice_chart
from treatment.current_v17 import formulation_chart
from treatment.current_v17 import blood_pressure_recall_chart
from treatment.current_v17 import comparators_chart, everyday_chart, full_chart, second_gene_chart

import decision
import explorer
import figures
import previous_figures
import round as study
from treatment.donor_check import donor_chart
from treatment.outside_growth import paired_chart
from treatment.what_changes import change_chart
from treatment.other_times import time_chart
from treatment.equal_repeats import cost_chart
from treatment.active_parent import fit_chart
from treatment.paired_trials import display as more_trials
from treatment.original_screens import display as screens
from treatment.cell_functions import display as cell_growth
from treatment.lower_dose import display as dose
from treatment.target_check import display as protein
from treatment.human_observations import display as exposure
from treatment.hidden_measures import display as hidden
from treatment.active_forms import display as forms
from treatment.repeat_value import display as again
from treatment.cell_readouts import display as marker
from treatment.tracked_times import display as clock
from treatment.nilotinib import display as nilotinib
from treatment.other_routes import display as other_routes
from treatment.plate_references import display as plate_references
from treatment.close_calls import display as close_calls
from treatment.blood_bands import display as blood_bands
from treatment.active_comparisons import display as active_comparisons
from treatment.missing_reports import display as missing_reports
from treatment.follow_up_groups import display as follow_up_groups
from treatment.matched_cells import display as matched_cells
from treatment.paired_levels import display as paired_levels
from treatment.tissue_check import display as tissue_check
from treatment.drug_readouts import display as drug_readouts
from treatment.wider_tests import display as wider_tests
from treatment.shared_placebo import display as shared_placebo
from treatment.trial_events import display as trial_events
from treatment.split_studies import display as split_studies
from treatment.new_screens import display as new_screens
from treatment.solvent_repeats import display as solvent_repeats
from treatment.repeat_pattern import display as repeat_pattern
from treatment.free_drug import display as free_drug
from treatment.borrow_cells import display as borrow_cells
from treatment.image_counts import display as image_counts
from treatment.specificity import display as three_patterns
from treatment.matched_trials import display as matched_trials
from treatment.reported_peaks import display as peaks
from treatment.current_v17 import blood_pressure_chart, matched_evidence_chart, rank_transfer_chart, completion_chart, response_chart, outside_chart, calibration_chart, inverse_chart, dad_chart, vitamin_chart, other_trials_chart, linked_chart, notation_chart, metabolic_chart, memory_chart, resveratrol_chart, prior_chart, attainable_chart, synapse_chart, expanded_chart
from treatment.plate_order import rank_figure
from score import read_outcomes, score

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "research"
PROJECTS = {
    "alz-perturb-gan": "Alzheimer’s",
    "copd-perturb-gan": "COPD",
    "osteoporosis-perturb-gan": "Osteoporosis",
}
URL = "https://github.com/difflabai/" + study.PROJECT
START = "<!-- begin scored round -->"
END = "<!-- end scored round -->"


def render(markdown):
    result = subprocess.run(
        [
            "pandoc",
            "--from=gfm",
            "--to=html5",
            "--wrap=none",
            "--section-divs",
            "--lua-filter",
            str(HERE / "links.lua"),
        ],
        input=markdown,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "DIFFLAB_REPO_URL": URL},
    )
    return result.stdout


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        anchor = dict(attrs).get("id")
        if anchor:
            self.ids.add(anchor)


def legacy_bookmarks():
    if not study.LEGACY_REPORT:
        return ""
    parser = Anchors()
    parser.feed((ROOT / "docs" / study.LEGACY_REPORT).read_text())
    anchors = json.dumps(sorted(parser.ids))
    target = json.dumps(study.LEGACY_REPORT)
    return (
        f"<script>function followStudyBookmark() {{ if ({anchors}.includes(location.hash.slice(1))) "
        f"location.replace({target} + location.search + location.hash); }} "
        "addEventListener('hashchange', followStudyBookmark); followStudyBookmark();</script>"
    )


def score_table(rows):
    table = [
        "| Ranking method | Passed / picks | Unresolved |",
        "| --- | ---: | ---: |",
    ]
    table.extend(
        f"| {r['method']} | {r['hits']} / {r['budget']} | {r['unresolved']} |"
        for r in rows
    )
    return "\n".join(table)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def followups():
    """A registered list remains visible while its outcome file is pending."""
    rounds = []
    blocks = []
    for path in sorted((HERE / "rounds").glob("*/round.json")):
        folder = path.parent
        info = json.loads(path.read_text())
        picks_file = folder / "picks.json"
        outcomes_file = folder / "outcomes.csv"
        picks = json.loads(picks_file.read_text())
        pending = not outcomes_file.exists()
        outcomes = (
            {key: None for ids in picks.values() for key in ids}
            if pending
            else read_outcomes(outcomes_file)
        )
        rows = score(picks, outcomes)
        files = [path, picks_file, ROOT / info["source"]]
        if not pending:
            files.append(outcomes_file)
        status = "Awaiting outcomes" if pending else "Scored"
        rounds.append(
            dict(
                id=folder.name,
                status=status,
                **info,
                results=rows,
                sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
            )
        )
        body = status + "." if pending else score_table(rows)
        blocks.append(
            f"### {info['title']}\n\n{info['endpoint']} {info['design']} "
            f"[Source]({info['source']}) · [Registered lists]({picks_file.relative_to(ROOT)})"
            f"\n\n{body}"
        )
    return rounds, blocks


def chart_html(markdown, path, chart):
    if not markdown.startswith("![") or not markdown.endswith(f"](docs/{path})"):
        raise ValueError(f"Expected docs/{path}")
    alt = escape(markdown[2 : markdown.rindex("](")])
    if not alt.strip() or not chart.rows:
        raise ValueError(f"Missing data or alt text for {path}")
    return f"""
    <figure>
      <a class="enlarge" href="{path}" aria-label="Open full-size chart. {alt}">
        <img src="{path}" width="540" height="{chart.height}" alt="{alt}">
      </a>
      <figcaption>
        <details><summary>View as a table</summary>{chart.table()}</details>
        <a href="{URL}/blob/main/research/treatment/{chart.source}">Source data</a>
      </figcaption>
    </figure>"""


LEAD = "daily-skills.svg" if comparators_chart.STUDY == "alz" else "comparators.svg"


def clinical_chart():
    """Use the exact same locked trials for the image and its text alternative."""
    if LEAD == "comparators.svg":
        title, subtitle, columns, rows = comparators_chart.table()
        return Chart(
            title=title,
            subtitle=subtitle,
            columns=columns,
            rows=rows,
            marks=[],
            height=int(ET.fromstring(comparators_chart.render()).attrib["height"]),
            source="current_v17/comparators/results.csv",
        )
    return Chart(
        title="Our four picks for daily skills among 39 medicines",
        subtitle="Lower ranks come first. Model and Tissue both use CellGemma.",
        columns=("Medicine", "Model", "Tissue", "Trial result"),
        rows=full_chart.headline_rows(),
        marks=[],
        height=int(ET.fromstring(full_chart.headline()).attrib["height"]),
        source="current_v17/full_decoder/picks.csv",
    )


def treatment_guide():
    """Keep the model checks and open question consistent across entry points."""
    start, end = "<!-- treatment guide -->", "<!-- end treatment guide -->"
    root = (ROOT / "README.md").read_text()
    guide = root.split(start)[1].split(end)[0].strip()
    other = (HERE / "treatment/README.md").read_text().split(start)[1].split(end)[0].strip()
    if guide.replace("](research/treatment/", "](") != other:
        raise ValueError("Inconsistent public treatment notes")
    heading, *answers = guide.split("\n\n### ")
    if not heading.startswith("## ") or len(answers) != 3:
        raise ValueError("Expected three short study notes")
    cards = []
    for message in answers:
        title, text = message.split("\n\n", 1)
        if len(text.split()) > 75 or "](" not in text:
            raise ValueError("Keep each answer concise with a link to the evidence")
        cards.append(f"<section><h3>{escape(title)}</h3>{render(text)}</section>")
    return (
        '<section class="wrap answer-guide" id="treatment-guide">'
        f'<h2>{escape(heading[3:])}</h2><div class="answers">{"".join(cards)}</div></section>'
    )


def feature(name, body, path, chart, models):
    blocks = body.split("\n\n")
    if name == "Drug search":
        if len(blocks) != 48:
            raise ValueError("Missing responder comparison")
        primary_head, primary_text, primary_notes, primary_figure = blocks[:4]
        del blocks[:4]
        forecast_head, forecast_text, forecast_figure = blocks[:3]
        del blocks[:3]
        if not forecast_head.startswith("### "):
            raise ValueError("Missing target comparison")
        forecast = Chart(
            title=target_forecast_chart.TITLE,
            subtitle=target_forecast_chart.SUBTITLE,
            columns=target_forecast_chart.COLUMNS,
            rows=target_forecast_chart.rows(),
            marks=[],
            height=target_forecast_chart.HEIGHT,
            source=target_forecast_chart.SOURCE,
        )
        pressure_head, pressure_text, pressure_figure = blocks[:3]
        del blocks[:3]
        reports_head, reports_text, reports_figure = blocks[:3]
        del blocks[:3]
        if not reports_head.startswith("### "):
            raise ValueError("Check the thirty-trial comparison")
        reports = Chart(
            title=matched_reports_chart.TITLE,
            subtitle=matched_reports_chart.SUBTITLE,
            columns=matched_reports_chart.COLUMNS,
            rows=matched_reports_chart.rows(),
            marks=[],
            height=matched_reports_chart.HEIGHT,
            source=matched_reports_chart.SOURCE,
        )
        if not pressure_head.startswith("### ") or not pressure_figure.endswith("](docs/blood-pressure.svg)"):
            raise ValueError("Check the blood pressure comparison")
        pressure = Chart(
            title=blood_pressure_chart.TITLE,
            subtitle=blood_pressure_chart.SUBTITLE,
            columns=blood_pressure_chart.COLUMNS,
            rows=blood_pressure_chart.rows(),
            marks=[],
            height=blood_pressure_chart.HEIGHT,
            source=blood_pressure_chart.SOURCE,
        )
        if not primary_head.startswith("### ") or not primary_figure.endswith("](docs/same-question.svg)"):
            raise ValueError("Check the matched trial summary")
        clinical = Chart(
            title=matched_evidence_chart.TITLE,
            subtitle=matched_evidence_chart.SUBTITLE,
            columns=matched_evidence_chart.COLUMNS,
            rows=matched_evidence_chart.rows(),
            marks=[],
            height=matched_evidence_chart.HEIGHT,
            source=matched_evidence_chart.SOURCE,
        )
        exit_head, exit_text, exit_figure = blocks[4:7]
        del blocks[4:7]
        if not exit_head.startswith("### ") or not exit_figure.endswith("](docs/completion.svg)"):
            raise ValueError("Check the trial withdrawal chart")
        departures = Chart(
            title=completion_chart.TITLE,
            subtitle=completion_chart.SUBTITLE + ". Exits per 100 people. The range is a 95% interval.",
            columns=completion_chart.COLUMNS,
            rows=completion_chart.table(),
            marks=[],
            height=completion_chart.HEIGHT,
            source="current_v17/completion/chart.csv",
        )
        ranking_head, ranking_text, ranking_figure = blocks[4:7]
        del blocks[4:7]
        if not ranking_head.startswith("### ") or not ranking_figure.endswith("](docs/rank-transfer.svg)"):
            raise ValueError("Check the drug ranking chart")
        rankings = Chart(
            title=rank_transfer_chart.TITLE,
            subtitle=rank_transfer_chart.SUBTITLE + ". Start is the best initial rule. Search includes ParticleGAN proposals. Rank 1 comes first.",
            columns=rank_transfer_chart.COLUMNS,
            rows=rank_transfer_chart.table(),
            marks=[],
            height=rank_transfer_chart.HEIGHT,
            source="current_v17/rank_transfer/predictions.csv",
        )
        response_head, response_text, response_figure = blocks[4:7]
        del blocks[4:7]
        if not response_head.startswith("### ") or not response_figure.endswith("](docs/response.svg)"):
            raise ValueError("Check the patient response chart")
        response = Chart(
            title=response_chart.TITLE,
            subtitle='A clinician’s overall assessment at 24 weeks. Each group has 83 ratings. These are counts in the higher-dose and placebo groups of one trial.',
            columns=('Rating', 'Drug', 'Placebo'),
            rows=response_chart.table(),
            marks=[],
            height=response_chart.HEIGHT,
            source="current_v17/responders/categories.csv",
        )
        outside_head, outside_text, outside_figure = blocks[4:7]
        del blocks[4:7]
        if not outside_head.startswith("### ") or not outside_figure.endswith("](docs/outside.svg)"):
            raise ValueError("Check the out-of-panel trial chart")
        outside = Chart(
            title=outside_chart.TITLE,
            subtitle='Average daily activity error on a 100-point scale. Lower is better. We required the stated minimum in each group for both tests.',
            columns=('Group size', 'Our model', 'No difference'),
            rows=outside_chart.table(),
            marks=[],
            height=outside_chart.HEIGHT,
            source="current_v17/outside/influence.csv",
        )
        if any(not blocks[i].startswith("### ") for i in (0, 4, 7, 10, 13, 16)):
            raise ValueError("Expected trials, follow-up and lab screen. See research/PROTOCOL.md")
        (
            verdict, finding, comparison, trial_figure, dad_head, dad_text, dad_figure,
            extra_head, extra_text, extra_figure,
            metabolic_head, metabolic_text, metabolic_figure,
            follow, evidence, limits,
            lab, counts, lab_figure, update, checks, scope, links,
        ) = blocks
        if not metabolic_figure.startswith("![") or not metabolic_figure.endswith("](docs/diabetes-choice.svg)"):
            raise ValueError("Missing diabetes medicine comparison")
        if not dad_figure.startswith("![") or not dad_figure.endswith("](docs/dad.svg)"):
            raise ValueError("Expected the active comparator chart")
        dad = Chart(
            title=dad_chart.TITLE,
            subtitle="Donepezil versus placebo at 24 weeks on a 100-point scale. Positive values favor donepezil.",
            columns=("Trial", "Forecast", "Trial estimate", "95% interval"),
            rows=dad_chart.table(),
            marks=[],
            height=dad_chart.HEIGHT,
            source="current_v17/dad/predictions.csv",
        )
        extra = Chart(
            title=vitamin_chart.TITLE,
            subtitle="The trial compared each add-on with placebo. Positive values favor the add-on.",
            columns=("Add-on", "Points kept", "95% interval", "Adjusted P"),
            rows=vitamin_chart.table(),
            marks=[],
            height=vitamin_chart.HEIGHT,
            source="current_v17/vitamin/effects.csv",
        )
        metabolic_alt = escape(metabolic_figure[2:metabolic_figure.rindex("](")])
        return f"""
{evidence_page.feature(render, chart_html)}
<section class="wrap priority" id="drug-search">
  <div>
    <p class="eyebrow">Earlier drug search</p>
    <h2>{escape(primary_head[4:])}</h2>
    {render(primary_text)}
    {render(primary_notes)}
  </div>
{chart_html(primary_figure, "same-question.svg", clinical)}
</section>
<section class="wrap priority" id="target-forecast">
  <div>
    <p class="eyebrow">Our forecasts and the trial results</p>
    <h2>{escape(forecast_head[4:])}</h2>
    {render(forecast_text)}
  </div>
{chart_html(forecast_figure, "target-forecast.svg", forecast)}
</section>
<details class="wrap more-results" id="clinical-comparisons">
  <summary>See more drug comparisons and model results</summary>
<section class="wrap priority" id="blood-pressure">
  <div>
    <p class="eyebrow">Checking other medicines</p>
    <h2>{escape(pressure_head[4:])}</h2>
    {render(pressure_text)}
  </div>
{chart_html(pressure_figure, "blood-pressure.svg", pressure)}
</section>
<section class="wrap priority" id="matched-reports">
  <div>
    <p class="eyebrow">30 diabetes trials</p>
    <h2>{escape(reports_head[4:])}</h2>
    {render(reports_text)}
  </div>
{chart_html(reports_figure, "matched-reports.svg", reports)}
</section>
<section class="wrap priority" id="initial-search">
  <div>
    <p class="eyebrow">Our earlier drug search</p>
    <h2>{escape(verdict[4:])}</h2>
    {render(finding)}
    {render(comparison)}
  </div>
{chart_html(trial_figure, LEAD, clinical_chart())}
</section>
<section class="wrap priority" id="trial-exits">
  <div>
    <p class="eyebrow">Why people left</p>
    <h2>{escape(exit_head[4:])}</h2>
    {render(exit_text)}
  </div>
{chart_html(exit_figure, "completion.svg", departures)}
</section>
<section class="wrap priority" id="rank-transfer">
  <div>
    <p class="eyebrow">Learning from two other diseases</p>
    <h2>{escape(ranking_head[4:])}</h2>
    {render(ranking_text)}
  </div>
{chart_html(ranking_figure, "rank-transfer.svg", rankings)}
</section>
<section class="wrap priority" id="improvement">
  <div>
    <p class="eyebrow">What counts as improvement?</p>
    <h2>{escape(response_head[4:])}</h2>
    {render(response_text)}
  </div>
{chart_html(response_figure, "response.svg", response)}
</section>
<section class="wrap priority" id="extra-trials">
  <div>
    <p class="eyebrow">Another 25 trials</p>
    <h2>{escape(outside_head[4:])}</h2>
    {render(outside_text)}
  </div>
{chart_html(outside_figure, "outside.svg", outside)}
</section>
<section class="wrap priority" id="donepezil">
  <div>
    <p class="eyebrow">Comparisons we recovered</p>
    <h2>{escape(dad_head[4:])}</h2>
    {render(dad_text)}
  </div>
{chart_html(dad_figure, "dad.svg", dad)}
</section>
<section class="wrap priority" id="vitamin-e">
  <div>
    <p class="eyebrow">An Alzheimer’s treatment comparison</p>
    <h2>{escape(extra_head[4:])}</h2>
    {render(extra_text)}
  </div>
{chart_html(extra_figure, "vitamin.svg", extra)}
</section>
<section class="wrap priority" id="diabetes-medicines">
  <div>
    <p class="eyebrow">Comparing diabetes medicines</p>
    <h2>{escape(metabolic_head[4:])}</h2>
    {render(metabolic_text)}
  </div>
  <figure>
    <a class="enlarge" href="diabetes-choice.svg" aria-label="Open full-size chart. {metabolic_alt}">
      <img src="diabetes-choice.svg" width="540" height="479" alt="{metabolic_alt}">
    </a>
  </figure>
</section>
<section class="wrap priority" id="trial-question">
  <div>
    <p class="eyebrow">What we’d check next</p>
    <h2>{escape(follow[4:])}</h2>
  </div>
  <div>
    {render(evidence)}
    {render(limits)}
  </div>
</section>
</details>
<section class="wrap comparison lab" id="lab-result">
  <div class="finding">
    <p class="eyebrow">Separate lab screen</p>
    <h2>{escape(lab[4:])}</h2>
    {render(counts)}
  </div>
{chart_html(lab_figure, path, chart)}
  <div class="context">
    {render(update)}
    <details id="checks">
      <summary>What were the two lab checks?</summary>
      {render(checks)}
      {render(scope)}
    </details>
    <div class="sources">{render(links)}</div>
  </div>
</section>"""
    if len(blocks) != 6 or not blocks[0].startswith("### "):
        raise ValueError(f"Expected six blocks in {name}. See research/PROTOCOL.md")
    headline = escape(blocks[0][4:])
    _, opening, takeaway, detail, figure, links = blocks
    anchor = name.lower().replace(" ", "-")
    model = name == "Model test"
    summary = "Compare model results" if model else "See the lab results"
    extra = ""
    if model:
        summary_text, question, alt, rest = models.split("\n\n", 3)
        before = render("\n\n".join([summary_text, question]))
        order = chart_html(alt, "order.svg", rank_figure.chart())
        replay = (
            '<p id="recipe-check"><strong>Galantamine in the cell screen.</strong> '
            'The cell scores alone put galantamine 13th of 39. It took a separate search combining several kinds of evidence to pick it. Choosing by trial size also kept it. '
            f'<a href="{URL}/blob/main/research/treatment/current_v17/FORMULATION_CHECK.md">See all five rankings</a></p>'
        )
        extra = f'<div id="what-did-the-models-add">{before}{order}{replay}{render(rest)}</div>'
    return f"""
<section id="{anchor}">
  <h2>{headline}</h2>
  {render(opening)}
  <div class="question">{render(takeaway)}</div>
  <details class="evidence">
    <summary>{summary}</summary>
    {render(detail)}
{chart_html(figure, path, chart)}
{extra}
    <div class="sources">{render(links)}</div>
  </details>
</section>"""


def program_links(*, all_studies=False):
    findings = "https://difflabai.github.io/copd-perturb-gan/findings.html"
    active = ' aria-current="page"'
    programs = [f'<a href="{findings}"{active if all_studies else ""}>All studies</a>']
    for slug, name in PROJECTS.items():
        local = slug == study.PROJECT
        current = active if local and not all_studies else ""
        url = "./" if local else f"https://difflabai.github.io/{slug}/"
        programs.append(f'<a href="{url}"{current}>{name}</a>')
    return "".join(programs)


def report(md, charts, medicines):
    intro, results, *parts = md.strip().split("\n## ")
    if results.splitlines()[0] != observations.HEADING:
        raise ValueError("Missing the current simulation results")
    sections = [part.split("\n", 1) for part in parts]
    names = [name for name, _ in sections]
    history = {
        "Earlier results": "Earlier cell studies and clinical comparisons",
        "Research approach": "How we chose what to test",
        "Candidate leaderboard": f"Earlier candidate rankings · {study.COUNT} {study.COUNT_LABEL}",
        "Benchmark leaderboard": "All model comparisons",
        "Evidence and reproduction": "Sources and reproduction",
    }
    if (
        not intro.startswith("# ")
        or names[:3] != list(charts)
        or names[3:] != ["What did the models add?", *history]
    ):
        raise ValueError("Use the common report title and section order")
    panels = [
        feature(name, body.strip(), *charts[name], sections[3][1].strip())
        for name, body in sections[:3]
    ]
    archive = []
    for name, body in sections[4:]:
        anchor = name.lower().replace(" ", "-")
        archive.append(
            f'<details id="{anchor}"><summary>{escape(history[name])}</summary>'
            f'<div class="record">{render(body.strip())}</div></details>'
        )
    title, method, lead = evidence_page.overview(intro, render, study.PROJECT)
    return Template((HERE / "page.html").read_text()).substitute(
        title=escape(title),
        slug="simulation",
        repo=URL,
        nav=program_links(),
        snapshot=study.AS_OF,
        medicines=explorer.panel(medicines, URL),
        lead=lead + observations.html() + treatment_guide(),
        earlier=panels[0],
        followup="".join(panels[1:]),
        description=escape(method),
        archive="\n".join(archive),
        legacy=legacy_bookmarks(),
    )


def reviewed_table(rows, path):
    """Expose only comparable measurements in the new download.

    Earlier screens retain their original records and checksums.
    """
    import csv
    import io

    held = {r["key"] for r in rows if r.get("material")}
    stream = io.StringIO()
    with (HERE / "treatment" / path).open(newline="", encoding="utf-8") as f:
        data = csv.DictReader(f)
        output = csv.DictWriter(stream, data.fieldnames, lineterminator="\n")
        output.writeheader()
        for item in data:
            if item["key"] not in held:
                output.writerow(item)
    return stream.getvalue()


def build():
    picks, outcomes = study.evaluate(ROOT)
    rows = score(picks, outcomes)
    receipt = {
        "project": study.PROJECT,
        "pool": study.POOL,
        "eligible": len(outcomes),
        "endpoint": study.ENDPOINT,
        "evaluation": study.EVALUATION,
        "source": study.SOURCE,
        "source_sha256": digest(ROOT / study.SOURCE),
        "results": rows,
    }
    additional, blocks = followups()
    receipt["followups"] = additional
    table = score_table(rows)
    md_path = ROOT / "RESEARCH.md"
    before, tail = md_path.read_text().split(START)
    _, after = tail.split(END)
    md = before + START + "\n\n" + table + "\n\n" + END + after
    md = observations.update(md, study.PROJECT)
    begin, tail = md.split("<!-- begin follow-ups -->")
    _, end = tail.split("<!-- end follow-ups -->")
    md = (
        begin
        + "<!-- begin follow-ups -->\n\n"
        + "\n\n".join(blocks)
        + "\n\n<!-- end follow-ups -->"
        + end
    )
    original = explorer.listed()
    extended = explorer.expanded(original)
    medicines = decision.current(extended)
    charts = {
        "Drug search": ("decision.svg", decision.results(study.NAME, medicines)),
        "Next experiment": ("search.svg", figures.candidates()),
        "Model test": ("methods.svg", figures.methods()),
    }
    html = report(md, charts, medicines)
    return {
        **{ROOT / "docs" / path: chart.svg() for path, chart in charts.values()},
        ROOT / "docs/completion.svg": completion_chart.render(),
        ROOT / "docs/blood-pressure.svg": blood_pressure_chart.render(),
        ROOT / "docs/word-recall.svg": blood_pressure_recall_chart.render(),
        ROOT / "docs/formulation-check.svg": formulation_chart.render(),
        ROOT / "docs/diabetes-choice.svg": diabetes_choice_chart.render(),
        ROOT / "docs/matched-reports.svg": matched_reports_chart.render(),
        ROOT / "docs/target-forecast.svg": target_forecast_chart.render(),
        ROOT / "docs/same-question.svg": matched_evidence_chart.render(),
        ROOT / "docs/rank-transfer.svg": rank_transfer_chart.render(),
        ROOT / "docs/response.svg": response_chart.render(),
        ROOT / "docs/outside.svg": outside_chart.render(),
        ROOT / "docs/people.svg": previous_figures.people().svg(),
        ROOT / "docs/candidates.svg": previous_figures.candidates().svg(),
        ROOT / "docs/everyday.svg": everyday_chart.render(),
        ROOT / "docs/comparators.svg": comparators_chart.render(),
        ROOT / "docs/decoder.svg": full_chart.render(),
        ROOT / "docs/daily-skills.svg": full_chart.headline(),
        ROOT / "docs/second-gene.svg": second_gene_chart.render(),
        md_path: md,
        ROOT / "docs/leaderboard.json": json.dumps(
            receipt, indent=2, ensure_ascii=False
        )
        + "\n",
        ROOT / "docs/index.html": html,
        **evidence_page.readmes(md),
        **evidence_page.pages(render, chart_html, study.NAME, URL, program_links()),
        **simulation_page.pages(render, URL, program_links()),
        ROOT / "docs/follow.html": explorer.follow.page(URL),
        ROOT / "docs/follow.csv": (HERE / "treatment/daily_function/results.csv").read_text(),
        ROOT / "docs/exams.html": explorer.exams.page(URL),
        ROOT / "docs/exams.csv": (HERE / "treatment/survey_exams/results.csv").read_text(),
        ROOT / "docs/trials.html": explorer.publish.page(
            URL, {r["key"]: decision.outcome(r)[0] for r in medicines}
        ),
        ROOT / "docs/order.svg": rank_figure.chart().svg(),
        ROOT / "docs/inverse.svg": inverse_chart.render(),
        ROOT / "docs/dad.svg": dad_chart.render(),
        ROOT / "docs/vitamin.svg": vitamin_chart.render(),
        ROOT / "docs/other-trials.svg": other_trials_chart.render(),
        ROOT / "docs/linked.svg": linked_chart.render(),
        ROOT / "docs/notation.svg": notation_chart.render(),
        ROOT / "docs/metabolic.svg": metabolic_chart.render(),
        ROOT / "docs/memory.svg": memory_chart.render(),
        ROOT / "docs/resveratrol.svg": resveratrol_chart.render(),
        ROOT / "docs/prior-use.svg": prior_chart.render(),
        ROOT / "docs/attainable.svg": attainable_chart.render(),
        ROOT / "docs/synapse.svg": synapse_chart.render(),
        ROOT / "docs/expanded.svg": expanded_chart.render(),
        ROOT / "docs/calibration.svg": calibration_chart.render(),
        ROOT / "docs/calibration-plates.svg": calibration_chart.plates(),
        ROOT / "docs/cell-tests.svg": explorer.cell_tests.chart().svg(),
        ROOT / "docs/cell-results.csv": (HERE / "treatment/cell_checks/lookup.csv").read_text(),
        ROOT / "docs/cell-tests.csv": (HERE / "treatment/cell_checks/cells.csv").read_text(),
        ROOT / "docs/cell-links.csv": (HERE / "treatment/cell_checks/comparison.csv").read_text(),
        ROOT / "docs/medicines.csv": explorer.export(original),
        ROOT / "docs/decisions.csv": decision.table(medicines),
        ROOT / "docs/flags.csv": (HERE / "treatment/flagged_samples/impact.csv").read_text(),
        ROOT / "docs/flag-checks.csv": (HERE / "treatment/flagged_samples/comparison.csv").read_text(),
        ROOT / "docs/plates.svg": figures.plates().svg(),
        ROOT / "docs/individual.csv": reviewed_table(medicines, "individual_wells/review.csv"),
        ROOT / "docs/individual-levels.csv": reviewed_table(medicines, "individual_wells/open_levels.csv"),
        ROOT / "docs/warnings.svg": figures.warnings().svg(),
        ROOT / "docs/warning-data.csv": (HERE / "treatment/growth_transfer/scores.csv").read_text(),
        ROOT / "docs/growth.csv": (HERE / "treatment/growth_panels/coverage.csv").read_text(),
        ROOT / "docs/new-tests.csv": (HERE / "treatment/growth_panels/proposed.csv").read_text(),
        ROOT / "docs/binding.csv": (HERE / "treatment/media_limits/limits.csv").read_text(),
        ROOT / "docs/blood.csv": (
            HERE / "treatment/exposure_gaps/thresholds.csv"
        ).read_text(),
        ROOT / "docs/coverage.svg": (
            HERE / "treatment/exposure_gaps/coverage.svg"
        ).read_text(),
        ROOT / "docs/comparisons.csv": (
            HERE / "treatment/direct_trials/comparisons.csv"
        ).read_text(),
        ROOT / "docs/trials.csv": (
            HERE / "treatment/clinical_overlap/protocols.csv"
        ).read_text(),
        ROOT / "docs/estimates.csv": (
            HERE / "treatment/clinical_overlap/alternatives.csv"
        ).read_text(),
        ROOT / "docs/repeats.csv": (HERE / "treatment/parent_levels/repeat_status.csv").read_text(),
        ROOT / "docs/partial.csv": (HERE / "treatment/parent_levels/single_status.csv").read_text(),
        ROOT / "docs/first-result.csv": (
            HERE / "treatment/exposure_gaps/stages.csv"
        ).read_text(),
        ROOT / "docs/measurements.csv": (
            HERE / "treatment/exposure_gaps/measurements.csv"
        ).read_text(),
        HERE / "treatment/coverage/current.csv": decision.table(original),
        HERE / "treatment/extended/current.csv": decision.table(extended),
        HERE / "treatment/bounds/current.csv": decision.table(
            decision.current(extended, snapshot="bounds")
        ),
        HERE / "treatment/clinical_levels/current.csv": decision.table(
            decision.current(extended, snapshot="clinical_levels")
        ),
        HERE / "treatment/common_levels/current.csv": decision.table(
            decision.current(extended, snapshot="common_levels")
        ),
        HERE / "treatment/exposure_gaps/current.csv": decision.table(
            decision.current(extended, snapshot="exposure_gaps")
        ),
        HERE / "treatment/available_peaks/current.csv": decision.table(
            decision.current(extended, snapshot="available_peaks")
        ),
        HERE / "treatment/plasma_review/current.csv": decision.table(
            decision.current(extended, snapshot="plasma_review")
        ),
        HERE / "treatment/parent_levels/current.csv": decision.table(medicines),
        ROOT / "docs/parent-blood.csv": (HERE / "treatment/parent_levels/bounds.csv").read_text(),
        ROOT / "docs/pair-limits.csv": (HERE / "treatment/source_check/coverage.csv").read_text(),
        ROOT / "docs/missing-tests.svg": change_chart.chart(),
        ROOT / "docs/missing-tests.csv": (HERE / "treatment/what_changes/gaps.csv").read_text(),
        ROOT / "docs/test-options.csv": (HERE / "treatment/what_changes/options.csv").read_text(),
        ROOT / "docs/closest.csv": (HERE / "treatment/what_changes/closest.csv").read_text(),
        ROOT / "docs/nilotinib.svg": nilotinib.svg(),
        ROOT / "docs/nilotinib-scores.csv": (HERE / "treatment/nilotinib/scores.csv").read_text(),
        ROOT / "docs/wider-tests.svg": wider_tests.svg(),
        ROOT / "docs/wider-tests.csv": (HERE / "treatment/wider_tests/results.csv").read_text(),
        ROOT / "docs/drug-readouts.svg": drug_readouts.svg(),
        ROOT / "docs/drug-readouts.csv": (HERE / "treatment/drug_readouts/results.csv").read_text(),
        ROOT / "docs/tissue-check.svg": tissue_check.svg(),
        ROOT / "docs/tissue-check.csv": (HERE / "treatment/tissue_check/results.csv").read_text(),
        ROOT / "docs/paired-levels.svg": paired_levels.svg(),
        ROOT / "docs/paired-levels.csv": (HERE / "treatment/paired_levels/all_drugs.csv").read_text(),
        ROOT / "docs/matched-cells.svg": matched_cells.svg(),
        ROOT / "docs/matched-cells.csv": (HERE / "treatment/matched_cells/gaps.csv").read_text(),
        ROOT / "docs/follow-up-groups.svg": follow_up_groups.svg(),
        ROOT / "docs/follow-up-groups.csv": (HERE / "treatment/follow_up_groups/results.csv").read_text(),
        ROOT / "docs/missing-reports.svg": missing_reports.svg(),
        ROOT / "docs/missing-reports.csv": (HERE / "treatment/missing_reports/trials.csv").read_text(),
        ROOT / "docs/active-comparisons.svg": active_comparisons.svg(),
        ROOT / "docs/active-comparisons.csv": (HERE / "treatment/active_comparisons/trials.csv").read_text(),
        ROOT / "docs/blood-bands.svg": blood_bands.svg(),
        ROOT / "docs/blood-bands.csv": (HERE / "treatment/blood_bands/lookup.csv").read_text(),
        ROOT / "docs/close-calls.svg": close_calls.svg(),
        ROOT / "docs/close-calls.csv": (HERE / "treatment/close_calls/examples.csv").read_text(),
        ROOT / "docs/plate-references.svg": plate_references.svg(),
        ROOT / "docs/plate-references.csv": (HERE / "treatment/plate_references/comparison.csv").read_text(),
        ROOT / "docs/other-routes.svg": other_routes.svg(),
        ROOT / "docs/other-routes.csv": (HERE / "treatment/other_routes/medicines.csv").read_text(),
        ROOT / "docs/shared-placebo.svg": shared_placebo.svg(),
        ROOT / "docs/shared-placebo.csv": (HERE / "treatment/shared_placebo/medicines.csv").read_text(),
        ROOT / "docs/trial-events.svg": trial_events.svg(),
        ROOT / "docs/trial-events.csv": (HERE / "treatment/trial_events/lookup.csv").read_text(),
        ROOT / "docs/split-studies.svg": split_studies.svg(),
        ROOT / "docs/split-studies.csv": (HERE / "treatment/split_studies/lookup.csv").read_text(),
        ROOT / "docs/new-screens.svg": new_screens.svg(),
        ROOT / "docs/new-screens.csv": (HERE / "treatment/new_screens/lookup.csv").read_text(),
        ROOT / "docs/solvent-repeats.svg": solvent_repeats.svg(),
        ROOT / "docs/solvent-repeats.csv": (HERE / "treatment/solvent_repeats/lookup.csv").read_text(),
        ROOT / "docs/repeat-pattern.svg": repeat_pattern.svg(),
        ROOT / "docs/repeat-pattern.csv": (HERE / "treatment/repeat_pattern/orders.csv").read_text(),
        ROOT / "docs/free-drug.svg": free_drug.svg(),
        ROOT / "docs/free-drug.csv": (HERE / "treatment/free_drug/medicines.csv").read_text(),
        ROOT / "docs/borrow-cells.svg": borrow_cells.svg(),
        ROOT / "docs/borrow-cells.csv": (HERE / "treatment/borrow_cells/outcomes.csv").read_text(),
        ROOT / "docs/image-counts.svg": image_counts.svg(),
        ROOT / "docs/image-counts.csv": (HERE / "treatment/image_counts/drugs.csv").read_text(),
        ROOT / "docs/three-patterns.svg": three_patterns.svg(),
        ROOT / "docs/three-patterns.csv": (HERE / "treatment/specificity/drugs.csv").read_text(),
        ROOT / "docs/matched-trials.svg": matched_trials.svg(),
        ROOT / "docs/matched-trials.csv": (HERE / "treatment/matched_trials/combined.csv").read_text(),
        ROOT / "docs/study-peaks.svg": peaks.svg(),
        ROOT / "docs/peak-medicines.csv": (HERE / "treatment/reported_peaks/medicines.csv").read_text(),
        ROOT / "docs/peak-readings.csv": (HERE / "treatment/reported_peaks/readings.csv").read_text(),
        ROOT / "docs/peak-levels.csv": (HERE / "treatment/reported_peaks/levels.csv").read_text(),
        ROOT / "docs/later-check.svg": clock.svg(),
        ROOT / "docs/clock-example.csv": (HERE / "treatment/tracked_times/examples.csv").read_text(),
        ROOT / "docs/clock-plans.csv": (HERE / "treatment/tracked_times/plans.csv").read_text(),
        ROOT / "docs/clock-warnings.csv": (HERE / "treatment/tracked_times/follow.csv").read_text(),
        ROOT / "docs/clock-models.csv": (HERE / "treatment/tracked_times/methods.csv").read_text(),
        ROOT / "docs/second-reading.svg": marker.svg(),
        ROOT / "docs/reading-funnel.csv": (HERE / "treatment/cell_readouts/figure.csv").read_text(),
        ROOT / "docs/reading-medicines.csv": (HERE / "treatment/cell_readouts/medicines.csv").read_text(),
        ROOT / "docs/reading-times.csv": (HERE / "treatment/cell_readouts/timing.csv").read_text(),
        ROOT / "docs/repeat-value.svg": again.svg(),
        ROOT / "docs/repeat-figure.csv": (HERE / "treatment/repeat_value/figure.csv").read_text(),
        ROOT / "docs/repeat-forecast.csv": (HERE / "treatment/repeat_value/metrics.csv").read_text(),
        ROOT / "docs/repeat-budgets.csv": (HERE / "treatment/repeat_value/expected.csv").read_text(),
        ROOT / "docs/repeat-medicines.csv": (HERE / "treatment/repeat_value/medicines.csv").read_text(),
        ROOT / "docs/drug-forms.svg": forms.svg(),
        ROOT / "docs/form-readings.csv": (HERE / "treatment/active_forms/levels.csv").read_text(),
        ROOT / "docs/form-peaks.csv": (HERE / "treatment/active_forms/samples.csv").read_text(),
        ROOT / "docs/form-comparisons.csv": (HERE / "treatment/active_forms/medicines.csv").read_text(),
        ROOT / "docs/form-lists.csv": (HERE / "treatment/active_forms/coverage.csv").read_text(),
        ROOT / "docs/recovered.svg": hidden.svg(),
        ROOT / "docs/recovered-studies.csv": (HERE / "treatment/hidden_measures/studies.csv").read_text(),
        ROOT / "docs/recovered-lists.csv": (HERE / "treatment/hidden_measures/coverage.csv").read_text(),
        ROOT / "docs/recovered-medicines.csv": (HERE / "treatment/hidden_measures/medicines.csv").read_text(),
        ROOT / "docs/recovered-ranges.csv": (HERE / "treatment/hidden_measures/intervals.csv").read_text(),
        ROOT / "docs/exposure.svg": exposure.svg(),
        ROOT / "docs/exposure-results.csv": (HERE / "treatment/human_observations/summary.csv").read_text(),
        ROOT / "docs/exposure-samples.csv": (HERE / "treatment/human_observations/samples.csv").read_text(),
        ROOT / "docs/exposure-chart.csv": (HERE / "treatment/human_observations/fluid.csv").read_text(),
        ROOT / "docs/protein.svg": protein.svg(),
        ROOT / "docs/protein-counts.csv": (HERE / "treatment/target_check/reach.csv").read_text(),
        ROOT / "docs/protein-medicines.csv": (HERE / "treatment/target_check/coverage.csv").read_text(),
        ROOT / "docs/protein-rankings.csv": (HERE / "treatment/target_check/completed.csv").read_text(),
        ROOT / "docs/lower-dose.svg": dose.svg(),
        ROOT / "docs/dose-overlap.csv": (HERE / "treatment/lower_dose/overlap.csv").read_text(),
        ROOT / "docs/dose-levels.csv": (HERE / "treatment/lower_dose/cases.csv").read_text(),
        ROOT / "docs/dose-rules.csv": (HERE / "treatment/lower_dose/performance.csv").read_text(),
        ROOT / "docs/growth-records.svg": cell_growth.svg(),
        ROOT / "docs/growth-lookup.csv": (HERE / "treatment/cell_functions/lookup.csv").read_text(),
        ROOT / "docs/growth-figure.csv": (HERE / "treatment/cell_functions/chart.csv").read_text(),
        ROOT / "docs/growth-rules.csv": (HERE / "treatment/cell_functions/methods.csv").read_text(),
        ROOT / "docs/screen-check.svg": screens.svg(),
        ROOT / "docs/screen-medicines.csv": (HERE / "treatment/original_screens/medicines.csv").read_text(),
        ROOT / "docs/screen-figure.csv": (HERE / "treatment/original_screens/chart.csv").read_text(),
        ROOT / "docs/screen-methods.csv": (HERE / "treatment/original_screens/methods.csv").read_text(),
        ROOT / "docs/trial-check.svg": more_trials.svg(),
        ROOT / "docs/trial-coverage.csv": (HERE / "treatment/paired_trials/medicines.csv").read_text(),
        ROOT / "docs/trial-groups.csv": (HERE / "treatment/paired_trials/pairs.csv").read_text(),
        ROOT / "docs/blood-fit.svg": fit_chart.chart(),
        ROOT / "docs/blood-plans.csv": (HERE / "treatment/active_parent/plans.csv").read_text(),
        ROOT / "docs/blood-evidence.csv": (HERE / "treatment/active_parent/studies.csv").read_text(),
        ROOT / "docs/blood-recheck.csv": (HERE / "treatment/active_parent/decisions.csv").read_text(),
        ROOT / "docs/repeat-cost.svg": cost_chart.chart(),
        ROOT / "docs/plate-needs.csv": (HERE / "treatment/equal_repeats/medicines.csv").read_text(),
        ROOT / "docs/repeat-rates.csv": (HERE / "treatment/equal_repeats/confirmation.csv").read_text(),
        ROOT / "docs/repeat-methods.csv": (HERE / "treatment/equal_repeats/methods.csv").read_text(),
        ROOT / "docs/times.svg": time_chart.chart(),
        ROOT / "docs/drug-times.csv": (HERE / "treatment/other_times/medicines.csv").read_text(),
        ROOT / "docs/compare-times.csv": (HERE / "treatment/other_times/transfer.csv").read_text(),
        ROOT / "docs/timing-models.csv": (HERE / "treatment/other_times/methods.csv").read_text(),
        ROOT / "docs/paired-checks.svg": paired_chart.chart(),
        ROOT / "docs/paired-checks.csv": (HERE / "treatment/outside_growth/next.csv").read_text(),
        ROOT / "docs/three-studies.csv": (HERE / "treatment/outside_growth/three_studies.csv").read_text(),
        ROOT / "docs/donors.svg": donor_chart.chart(),
        ROOT / "docs/donors.csv": (HERE / "treatment/donor_check/levels.csv").read_text(),
        ROOT / "docs/donor-models.csv": (HERE / "treatment/donor_check/models.csv").read_text(),
        ROOT / "docs/checked-groups.csv": (HERE / "treatment/source_check/checked.csv").read_text(),
        ROOT / "docs/other-peaks.csv": (HERE / "treatment/parent_levels/alternatives.csv").read_text(),
        ROOT / "docs/blood-studies.csv": (HERE / "treatment/plasma_review/bounds.csv").read_text(),
        ROOT / "docs/blood-sources.csv": (HERE / "treatment/plasma_review/agreement.csv").read_text(),
        ROOT / "docs/next-pairs.csv": (HERE / "treatment/missing_levels/comparisons.csv").read_text(),
        ROOT / "docs/gaps.csv": (HERE / "treatment/parent_levels/gaps.csv").read_text(),
        ROOT / "docs/material.csv": (HERE / "treatment/available_peaks/adjustments.csv").read_text(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.check:
            if not path.exists() or path.read_text() != data:
                raise SystemExit(f"Stale output: {path.relative_to(ROOT)}")
        else:
            path.write_text(data)
    print(
        "Verified" if args.check else "Built",
        study.NAME,
        "research report and shortlist results",
    )
