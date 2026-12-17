"""Show the time at which a previously unremarkable reading raised a warning."""

import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


STORY = json.loads((HERE / "story.json").read_text())
MED = {r["key"]: r for r in table("medicines.csv")}


def subset(col):
    return {k for k, r in MED.items() if r[col] == "True"}


PAIR = subset("floor_pair")
ANY = subset("floor_new")
NEW = subset("floor_new_pair")
MISSING = {k for k in PAIR if MED[k]["result"] == "Too little data"}
if not (
    NEW <= ANY <= PAIR
    and STORY["id"] in NEW
    and list(map(len, [subset("all_pair"), PAIR, NEW, MISSING])) == STORY["counts"]
):
    raise ValueError("time series")
ROWS = table("examples.csv")
H = 362
ALT = (
    STORY["name"]
    + " at "
    + str(STORY["at"])
    + " µM. "
    + STORY["read"]
    + " at 8, 16, 24, 32 and 40 hours, in points. "
    + ", ".join(str(round(float(r["points"]))) for r in ROWS)
    + ". Warning at 30."
)


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" width="460" height="{H}" role="img" aria-labelledby="title desc"><title id="title">{escape(STORY["name"])} over time</title><desc id="desc">{escape(ALT)}</desc><rect width="460" height="{H}" fill="#f1f6f9" rx="12"/><g font-family="Arial,sans-serif" fill="#173550">'
    ]

    def txt(x, y, v, size=18, b=400, end="start", color="#173550"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" text-anchor="{end}" fill="{color}">{escape(str(v))}</text>'
        )

    txt(18, 33, STORY["name"] + " at " + str(STORY["at"]) + " µM", 23, 700)
    txt(18, 61, STORY["read"], 19)

    def ym(v):
        return round(254 - float(v) * 1.55, 1)

    def line(x, y, z, t, stroke="#b4c6d4", width=1, add=""):
        out.append(
            f'<path d="M{x} {y} L{z} {t}" stroke="{stroke}" stroke-width="{width}" fill="none" {add}/>'
        )

    for v in [0, 60, 100]:
        line(18, ym(v), 442, ym(v))
    y = ym(30)
    line(18, y, 442, y, "#963900", 2, 'stroke-dasharray="6 5"')
    txt(22, y - 9, "Warning at 30", 17, 700, color="#923600")
    pts = [(44 + 93 * i, ym(r["points"])) for i, r in enumerate(ROWS)]
    for i in range(4):
        line(*pts[i], *pts[i + 1], "#1e496a", 3)
    for r, (x, y) in zip(ROWS, pts, strict=True):
        val = float(r["points"])
        tone = "#993500" if val >= 30 else "#173d61"
        label = round(val)
        out.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{tone}" stroke="white" stroke-width="1.7"/>'
        )
        txt(
            x,
            y + (27 if 14 <= val < 38 else -12),
            str(label).replace("-", "−"),
            19,
            700,
            "middle",
            tone,
        )
        txt(x, 301, r["hour"] + " h", 18, 400, "middle")
    txt(230, 339, "Hours after exposure • change in points", 18, 400, "middle")
    return "".join(out) + "</g></svg>\n"


def note(key):
    if key not in NEW:
        return ""
    return '<span class="human-note">The same warning appeared late at two concentrations within the earlier blood estimate. <a href="#later-check">See the timing check</a></span>'


def section(url):
    def link(k, label, ids):
        return f'<a href="#clock{k}">{escape(label)} ({len(ids)})</a>'

    return f"""
  <details id="later-check">
    <summary>{escape(STORY["question"])}</summary>
    <p><strong>{escape(STORY["take"])}</strong> All {len(PAIR)} had two or more concentrations within our earlier blood estimate. Of those, {len(MISSING)} still lack evidence for the original decision.</p>
    <p>We followed the same drug sample over time. We counted a new warning if the reading was below our cutoff at 8 and 16 hours and reached it at both 32 and 40 hours. We required the same pattern at two concentrations in the same test.</p>
    <figure style="margin:1.1rem 0"><a href="later-check.svg"><img width="460" height="{H}" src="later-check.svg" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>One sample at one concentration. The values show how far a lab signal moved. They don’t count dead cells. <a href="clock-example.csv">Chart data</a></figcaption></figure>
    <p>{escape(STORY["example"])} {escape(STORY["note"])}</p>
    <span id="clocknew"></span><span id="clockpair"></span><span id="clockmissing"></span>
    <p>{link("new", "Delayed warning at two levels", NEW)} · {link("missing", "Previously missing comparisons", MISSING)} · {link("pair", "All checked twice", PAIR)}</p>
    <p><strong>Does this change the next test?</strong> {escape(STORY["next"])}</p>
    <p><strong>Should we rely on the early reading?</strong> We tested predictions on 282 other medicines across the three searches. Combining early readings cut squared prediction error by 13–22% compared with using the last one alone. Waiting until 24 hours cut it by 53–70%. ParticleGAN did worse than the early readings alone.</p>
    <p>These two cell lines can warn us about problems. They cannot show that a drug works or is safe in people. <a href="{url}/blob/main/research/treatment/tracked_times/README.md">Review the evidence</a> · <a href="clock-warnings.csv">Warnings</a> · <a href="clock-models.csv">Prediction errors</a> · <a href="clock-plans.csv">Research plans</a></p>
  </details>
"""
