"""Show observations for the compound measured in blood."""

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
MED = {r["key"]: r for r in table("medicines.csv")}
RELATED = {k for k, r in MED.items() if r["product"]}
TWO = {k for k, r in MED.items() if int(r["two_views"])}
REPEAT = {k for k, r in MED.items() if int(r["two_plates"])}
HOLD = {k for k, r in MED.items() if int(r["main_hold"])}
LOWER = {k for k, r in MED.items() if int(r["lower_hold"])}
if [len(k) for k in (RELATED, TWO, REPEAT, HOLD)] != STORY["tags"]:
    raise ValueError("coverage")
if not REPEAT <= TWO <= RELATED or any(not int(MED[k]["all_miss"]) for k in TWO):
    raise ValueError("product decisions")
KEY = STORY["key"]
BRAIN = STORY["code"] == "alz"
(SAMPLE,) = [s for s in table("samples.csv") if s["code"] == STORY["source"]]
LAB = {
    float(s["dose"]): s
    for s in table("levels.csv")
    if s["lab_key"] == KEY and s["view"] == "plates"
}
TOP = float(SAMPLE["free_max"])
H = 344
if BRAIN:
    (level,) = LAB
    single = LAB[level]
    ratio = round(level / TOP)
    if (
        ratio != 45
        or int(single["plates"]) != 2
        or not (
            float(single["min_direct"])
            < float(single["threshold"])
            < float(single["max_direct"])
        )
    ):
        raise ValueError(KEY)
    ALT = f"Sulindac sulfide. The only lab level was {level:g} micromolar. The larger estimated free blood peak was {TOP:.3f} micromolar. The lab level was {ratio} times higher."
else:
    (pair,) = [
        s
        for s in table("selected.csv")
        if s["code"] == STORY["source"]
        and s["view"] == "plates"
        and s["kind"] == "free"
    ]
    points = [LAB[float(pair[k])] for k in ["low", "high"]]
    if any(
        float(t["max_direct"]) > float(t["threshold"])
        or float(t["max_pg"]) > float(t["pg_threshold"])
        for t in points
    ):
        raise ValueError("plate check")
    total = sum(int(t["plates"]) for t in points)
    ALT = (
        STORY["subject"]
        + ". No plates cleared the gene target at either level. "
        + " and ".join(
            f"{t['plates']} plates at {float(t['dose']):.3g} micromolar" for t in points
        )
        + "."
    )


def note(key):
    r = MED[key]
    m = []
    if key in HOLD:
        m.append(
            "Check this earlier miss. The blood study mainly measured a different chemical."
        )
    elif key in LOWER:
        m.append(
            "The original lab levels exceed the newer estimates for this molecule. Treat this earlier miss as uncertain."
        )
    if key in RELATED:
        msg = "We also checked " + r["product"] + ". "
        if key in TWO:
            msg += "It fell short at the levels people could reach."
        elif int(r["plates_groups"]):
            msg += "The individual samples gave us two levels. The published profiles did not."
        else:
            msg += "We couldn’t verify a pair of readings within the estimated free level in blood."
        m.append(msg)
    if not m:
        return ""
    return f'<span class="human-note"><strong>{escape(" ".join(m))}</strong> <a href="#active-forms">Check the drug forms</a></span>'


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="{H}" viewBox="0 0 460 {H}" role="img" aria-labelledby="title desc"><title id="title">{escape(STORY["subject"])}</title><desc id="desc">{escape(ALT)}</desc><rect width="460" height="{H}" rx="12" fill="#f2f6f9"/><g font-family="Arial, sans-serif" fill="#142e46">'
    ]

    def txt(x, y, s, size=18, bold=400, color="#142e46", end="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{end}" fill="{color}" font-size="{size}" font-weight="{bold}">{escape(s)}</text>'
        )

    txt(20, 37, STORY["subject"], 24, 700)
    if BRAIN:
        txt(20, 70, "Was the lab level within reach?", 20)
        for j, (label, num) in enumerate(
            [("Only lab level", level), ("Larger blood estimate", TOP)]
        ):
            y = 119 + j * 75
            txt(20, y, label, 19, 600)
            txt(440, y, f"{num:.3g} µM", 20, 700, end="end")
            out.append(
                f'<rect x="20" y="{y + 11}" width="420" height="17" rx="3" fill="#dae5ed"/><rect x="20" y="{y + 11}" width="{420 * num / level:.2f}" height="17" rx="3" fill="#30627c"/>'
            )
        txt(20, 273, f"About {ratio} times higher in the lab.", 23, 700)
        txt(20, 310, "The two plates also disagreed.", 20)
    else:
        txt(20, 70, "How many plates met the gene target?", 20)
        for j, p in enumerate(points):
            y = 115 + j * 75
            txt(20, y, f"Lab level · {float(p['dose']):.3g} µM", 19, 600)
            txt(440, y, f"0 of {p['plates']}", 21, 700, end="end")
            for i in range(int(p["plates"])):
                x = 34 + 44 * i
                out.append(
                    f'<circle cx="{x}" cy="{y + 29}" r="13" fill="#d8e4ed" stroke="#536b81" stroke-width="1.5"/><path d="M{x - 6} {y + 29}h12" stroke="#30485a" stroke-width="3" stroke-linecap="round"/>'
                )
        txt(20, 278, f"0 of {total} plates cleared the target.", 23, 700)
        txt(20, 311, "Both ways of scoring agreed.", 20)
    return "".join(out) + "</g></svg>\n"


def section(url):
    tags = [
        ("match", "Matching products", RELATED),
        ("pair", "Two readings in range", TWO),
        ("repeat", "Two plates at each level", REPEAT),
        ("hold", "Earlier misses to check", HOLD),
    ]
    anchors = "".join(f'<span id="form{tag}"></span>' for tag, _, keys in tags if keys)
    links = " · ".join(
        f'<a href="#form{tag}">{name} ({len(keys)})</a>'
        for tag, name, keys in tags
        if keys
    )
    caption = (
        "The blood estimate is for the free part of the drug. It can’t establish the amount available to brain cells."
        if BRAIN
        else "Each circle represents one laboratory plate. We scored the readings against both the measured pattern and the pattern from ParticleGAN. The plates come from the same experiment."
    )
    return f"""
  <details id="active-forms">
    <summary>{escape(STORY["title"])}</summary>
    <p><strong>{escape(STORY["lead"])}</strong> {escape(STORY["focus"])}</p>
    <figure style="margin:1.1rem 0"><a href="drug-forms.svg"><img width="460" height="{H}" src="drug-forms.svg" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>{caption} Levels are in micromoles per litre (µM). <a href="form-readings.csv">Lab data</a> · <a href="form-peaks.csv">Blood data</a></figcaption></figure>
    <p>{escape(STORY["measure"])}</p>
    <p>{escape(STORY["caveat"])}</p>
    {anchors}
    <p>{links}</p>
    <p><a href="{url}/blob/main/research/treatment/active_forms/README.md">Methods and sources</a> · <a href="form-comparisons.csv">All medicines</a> · <a href="form-lists.csv">Compare the lists</a></p>
  </details>
"""
