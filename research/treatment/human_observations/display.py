"""Surface the difference between a test level within reach and a passing result."""

import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((HERE / name).read_text())


STORY = obj("story.json")
COUNTS = obj("counts.json")
STUDY = COUNTS["study"]
BRAIN = STUDY == "alz"
ROWS = {r["key"]: r for r in table("summary.csv")}
PEAK = {k for k, r in ROWS.items() if int(r["peak_summaries"])}
FITS = {k for k, r in ROWS.items() if int(r["paired_peaks"])}
ROBUST = {k for k, r in ROWS.items() if r["miss_at_all_higher"] == "True"}
FLUID = {k for k, r in ROWS.items() if r["spinal_fluid"]}
BASE = COUNTS["results"]
if len(ROBUST) != BASE["all_miss"] or not FITS <= PEAK:
    raise ValueError("filters")
H = 380
if BRAIN:
    points = [r for r in table("fluid.csv") if r["name"] == "nilotinib"]
    high = float(points[0]["higher_nM"])
    values = [float(r["total_nM"]) for r in points]
    if len(FLUID) != 16 or len(values) != 2 or any(v < high for v in values):
        raise ValueError("CSF")
    ALT = "Both reported nilotinib peaks in spinal fluid, 3.46 and 4.70 nM, were above the higher proposed lab level of 2.44 nM. Both gene tests are still missing."
else:
    points = [
        r
        for r in table("vismodegib.csv")
        if r["epoch"].startswith("days")
        and r["view"] == "profile"
        and r["factor"] == "1"
    ]
    high = float(points[0]["first_pair_uM"])
    values = [float(r["floor_uM"]) for r in points]
    yes = sum(v >= high for v in values)
    if (
        yes != STORY["yes"]
        or len(points) != 6
        or any(r["pair"] == "True" and r["both_miss"] != "True" for r in points)
    ):
        raise ValueError("free peaks")
    ALT = f"Vismodegib. {yes} of six later blood measurements covered two lab readings. All {yes} comparisons fell short. The readings come from three groups at two times in one study."


def note(key):
    r = ROWS[key]
    if key in FLUID:
        msg = f"Spinal fluid check. {r['spinal_fluid'].capitalize()}."
    elif key in FITS:
        msg = f"In {r['paired_peaks']} of {r['peak_summaries']} group summaries, the blood level covered two lab tests. Each comparison fell short."
    elif key in PEAK:
        msg = "The new blood studies showed too little free drug to check two lab readings."
    elif key in ROBUST:
        msg = (
            "A higher blood estimate alone couldn’t turn these lab results into a pass."
        )
    else:
        return ""
    return f'<span class="human-note">{escape(msg)} <a href="#exposure">See the checks</a></span>'


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="{H}" viewBox="0 0 460 {H}" role="img" aria-labelledby="title desc"><title id="title">Did people reach the lab levels?</title><desc id="desc">{escape(ALT)}</desc><rect width="460" height="{H}" rx="12" fill="#f2f6f9"/><g font-family="Arial, sans-serif" fill="#142e46">'
    ]

    def text(x, y, s, size=18, bold=400, color="#142e46", end="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{end}" fill="{color}" font-size="{size}" font-weight="{bold}">{escape(s)}</text>'
        )

    def bar(x, y, w, color):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w:.1f}" height="16" rx="3" fill="{color}"/>'
        )

    if BRAIN:
        text(18, 36, "Nilotinib in spinal fluid", 25, 700)
        text(18, 65, "One small Alzheimer’s trial", 19)
        for j, (name, v) in enumerate(
            zip(
                ["Higher proposed lab level", "Earlier peak", "Later peak"],
                [high, *values],
                strict=True,
            )
        ):
            y = 111 + 66 * j
            text(18, y, name, 19, 600)
            text(440, y, f"{v:.2f} nM", 20, 700, end="end")
            bar(18, y + 11, 420, "#dce6ee")
            bar(18, y + 11, 420 * v / 5, "#566779" if j == 0 else "#276782")
        text(18, 316, "Both peaks reached the lab level.", 22, 700)
        text(18, 347, "We still need both gene tests.", 21)
    else:
        text(18, 35, "Vismodegib in blood", 25, 700)
        text(18, 65, "Did the level cover two lab tests?", 21)
        text(18, 108, "Group", 18, 600)
        text(237, 108, "Days 29–36", 18, 600, end="middle")
        text(378, 108, "Days 50–57", 18, 600, end="middle")
        for i, (arm, label) in enumerate([("QD", "A"), ("TIW", "B"), ("QW", "C")]):
            y = 149 + i * 47
            text(18, y, "Group " + label, 19, 500)
            group = sorted(
                [r for r in points if r["arm"] == arm], key=lambda r: r["epoch"]
            )
            if len(group) != 2:
                raise ValueError("study groups")
            for j, r in enumerate(group):
                x = 237 + 141 * j
                ok = r["pair"] == "True"
                out.append(
                    f'<rect x="{x - 62}" y="{y - 26}" width="124" height="37" rx="5" fill="{"#dcebf3" if ok else "#f3e5c9"}"/>'
                )
                text(
                    x,
                    y,
                    "Yes" if ok else "Too low",
                    20,
                    700,
                    "#174f68" if ok else "#744512",
                    "middle",
                )
        text(18, 307, f"0 of {yes} passed the gene check.", 24, 700)
        text(18, 345, "The same groups were checked twice.", 19)
    return "".join(out) + "</g></svg>\n"


def section(url):
    link = url + "/blob/main/research/treatment/human_observations/"
    groups = [
        ("peak", "Blood data", PEAK),
        ("fits", "Two lab levels in range", FITS),
        ("robust", "Still short at every higher level", ROBUST),
        ("fluid", "Spinal fluid review", FLUID),
    ]
    tags = "".join(
        f'<span id="exposure{tag}"></span>' for tag, _, keys in groups if keys
    )
    links = " · ".join(
        f'<a href="#exposure{tag}">{label} ({len(keys)})</a>'
        for tag, label, keys in groups
        if keys
    )
    title = (
        "Could the drug reach the proposed levels in spinal fluid?"
        if BRAIN
        else "Did the blood tests let us compare more medicines?"
    )
    caption = (
        "These are estimates for the group. The study sampled people at different times."
        if BRAIN
        else "One study, three groups. Reusing a lab reading doesn’t make it an independent repeat."
    )
    return f"""
  <details id="exposure">
    <summary>{title}</summary>
    <p><strong>{escape(STORY["lead"])}</strong> {escape(STORY["intro"])}</p>
    <figure style="margin:1.1rem 0"><a href="exposure.svg"><img src="exposure.svg" width="460" height="{H}" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>{caption} <a href="exposure-chart.csv">Chart data</a></figcaption></figure>
    <p>{escape(STORY["focus"])} <a href="{link}{STORY["dest"]}">{escape(STORY["source"])}</a></p>
    <p><a href="#nilotinib">Did people taking nilotinib manage daily tasks any better?</a></p>
    <p>{escape(STORY["other"])}</p>
    <p><strong>Would a higher blood estimate help?</strong> For {len(ROBUST)} of {BASE["pair"]} previously assessed medicines, every pair the original rule would choose at a higher estimate still fell short. Those medicines need a different test to change the result.</p>
    {tags}
    <p>{links}</p>
    <p><a href="{link}README.md">What changed</a> · <a href="exposure-results.csv">All medicines</a> · <a href="exposure-samples.csv">Blood and lung data</a></p>
  </details>
"""
