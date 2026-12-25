"""Put each two-concentration result next to its six runs and growth check."""

from html import escape

import simulation_page as study

HEADING = "Results by medicine"
ORIGINAL_RANKING = (
    "https://github.com/difflabai/alz-perturb-gan/blob/"
    "14bf83741c4b1aa0987bc5c839228a8af7ed208e/research/treatment/simulation/levels/high/ranks.csv"
)
COLUMNS = ("Medicine", "Higher", "Lower", "Runs closer at both", "Cell growth")
GROWTH_NOTE = "The cell growth check cannot establish safety."
GROWTH = {
    "Growth data incomplete": "Incomplete",
    "No warning in the growth screen": "No warning",
    "Cell growth warning": "Warning",
}


def observations():
    panel = sorted(study.records(), key=lambda r: r["rank"])
    if [r["rank"] for r in panel] != list(range(1, len(panel) + 1)):
        raise ValueError("Missing or repeated higher concentration rank")
    for r in panel:
        high, low = r["values"]["particles"]
        if r["rank"] > 3 and min(high, low) <= 0:
            continue
        votes = [min(pair["particles"]) > 0 for pair in r["runs"]]
        if sum(votes) != r["fits"]["particles"]:
            raise ValueError("Disagreement between the displayed runs and count")
        yield {
            "rank": r["rank"],
            "url": f"simulation.html?drug={r['id']}&runs=1#explore",
            "name": r["name"],
            "values": (
                study.fmt(high),
                study.fmt(low),
                f"{sum(votes)} of {len(votes)}",
                GROWTH[r["growth"]],
            ),
            "votes": votes,
        }


def description(entries):
    choice = "We chose the first three medicines using only the higher concentration."
    if len(entries) > 3:
        choice += " The remaining rows include every other medicine whose average gap narrowed at both concentrations."
    else:
        choice += " We then checked the lower concentration across the full panel."
    legend = (
        "The percentages show the average change in the gap between simulated gene patterns. "
        "A plus sign means closer and a minus sign means farther apart."
    )
    return choice, legend


def comparison():
    controls = {r["method"]: r for r in study.rows("levels/controls.csv")}
    n = controls["particles"]["panel"]
    half, planned, twice = (controls[k]["both"] for k in study.STEPS)
    return (
        "Lab measurements told us which genes rose or fell. We kept both concentrations fixed and varied how far the model moved in that direction. "
        f"At 5% of the distance between the two observed group averages, {half} of {n} medicines moved closer at both levels. "
        f"At the planned 10% shift, the count was {planned}. At 20%, it was {twice}."
    )


def markdown(project):
    prefix = f"https://difflabai.github.io/{project}/"
    entries = list(observations())
    intro, legend = description(entries)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|:--|--:|--:|--:|:--|"]
    for entry in entries:
        label = f"{entry['rank']}. [{entry['name']}]({prefix}{entry['url']})"
        lines.append("| " + " | ".join([label, *entry["values"]]) + " |")
    return "\n\n".join(
        [
            "## " + HEADING,
            intro,
            legend,
            "\n".join(lines),
            "The six runs used overlapping training samples. " + GROWTH_NOTE,
            comparison(),
            f"[Original ranking]({ORIGINAL_RANKING}) · [Compare all medicines]({prefix}simulation.html#explore) · [View the model checks]({prefix}simulation.html#checks)",
        ]
    )


def update(report, project):
    """Derive the same table for the report and both READMEs at build time."""
    previous, rest = report.split("\n## Drug search\n", 1)
    opening = previous.split(f"\n## {HEADING}\n", 1)[0].strip()
    return f"{opening}\n\n{markdown(project)}\n\n## Drug search\n{rest}"


def run_marks(entry):
    # Adjacent pairs are the two seeds trained on one split. The count is text.
    marks = "".join(
        '<i class="closer"></i>' if yes else "<i></i>" for yes in entry["votes"]
    )
    return f'<span class="run-marks" aria-hidden="true">{marks}</span>'


def html():
    entries = list(observations())
    intro, legend = description(entries)
    header = "".join(f'<th scope="col">{s}</th>' for s in COLUMNS)
    rows = []
    for entry in entries:
        link = f'<a href="{escape(entry["url"])}">{escape(entry["name"])}</a>'
        cells = []
        for label, value in zip(COLUMNS[1:], entry["values"], strict=True):
            mark = run_marks(entry) if label == COLUMNS[3] else ""
            cells.append(f'<td data-label="{label}">{value}{mark}</td>')
        rows.append(
            f'<tr><th scope="row"><span>{entry["rank"]}.</span> {link}</th>{"".join(cells)}</tr>'
        )
    return f"""
<section class="wrap observations" id="results-by-medicine" aria-labelledby="medicine-observations">
  <h2 id="medicine-observations">{HEADING}</h2>
  <p>{intro}</p>
  <p>{legend}</p>
  <table>
    <caption>Rank at the higher concentration, before rounding</caption>
    <thead><tr>{header}</tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
  <p class="run-note">A filled dot means the gap narrowed at both concentrations in that run. Each pair used the same training samples. Select a medicine to see all six runs. {GROWTH_NOTE}</p>
  <div class="assumptions">
    <h3>What changed with the size of the simulated shift?</h3>
    <p>{comparison()}</p>
    <p><a href="{ORIGINAL_RANKING}">Original ranking</a> · <a href="simulation.html#explore">Compare all medicines</a> · <a href="simulation.html#checks">View the model checks</a></p>
  </div>
</section>"""
