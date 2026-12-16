"""Show the exact overlap and why the lower concentration still matters."""

import csv
import json
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent


def obj(name):
    return json.loads((BASE / name).read_text())


def table(name):
    with (BASE / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


C = obj("summary.json")
S = obj("story.json")
A = obj("overlap.json")
MEDS = {r["key"]: r for r in table("cases.csv")}
CHECKED = {k for k, r in MEDS.items() if r["known"] == "1"}
OVER = {k for k in CHECKED if float(MEDS[k]["l_all"]) > A["plate_cut"]}
REPEAT = {k for k in CHECKED if MEDS[k]["l_repeat"] == "1"}
SKIP = {k for k in CHECKED if MEDS[k]["below"] == "1"}
H = 322
ALT = f"At the same concentration for {A['n']} medicines, {A['earlier']} cleared the earlier cutoff, {A['now']} cleared the cutoff for combined plate readings and {A['repeat']} passed on the first plate and on the rest combined. {A['confirmed']} passed all three checks."


def note(key):
    if key not in CHECKED:
        return ""
    r = MEDS[key]
    verdict = (
        "passed the repeat check"
        if key in REPEAT
        else "passed only when we combined plates"
        if key in OVER
        else "fell short when we combined plates"
    )
    if key in SKIP:
        text = "The shortcut would have skipped this drug."
    else:
        text = "The shortcut kept this drug for testing."
    return f'<span class="human-note">At {float(r["low_uM"]):.3g} µM the gene reading {verdict}. {text} <a href="#lower-dose">Check the shortcut</a></span>'


def svg():
    dark = "#142f48"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" role="img" aria-labelledby="title detail" font-family="system-ui,sans-serif"><title id="title">How many drugs cleared the gene target?</title><desc id="detail">{escape(ALT)}</desc><rect width="460" height="{H}" rx="16" fill="#f4f8fb"/>'
    ]

    def label(x, y, s, size=18, bold=550, c=dark):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{c}">{escape(s)}</text>'
        )

    label(18, 35, f"Same {A['n']} drugs, same lower level", 22, 735)
    label(18, 63, "Number that cleared each gene test", 19)
    maximum = max(1, A["earlier"], A["now"], A["repeat"])
    for j, (cap, key, color) in enumerate(
        [
            ("Earlier scoring method", "earlier", "#345b7c"),
            ("All plates combined", "now", "#1a699a"),
            ("First plate and the rest", "repeat", "#12645d"),
        ]
    ):
        y = 103 + 67 * j
        label(18, y, cap, 20, 620)
        out.append(
            f'<text x="438" y="{y}" text-anchor="end" font-size="24" font-weight="735" fill="{color}">{A[key]}</text>'
        )
        out.append(
            f'<rect x="19" y="{y + 10}" width="420" height="15" rx="3" fill="#dae4ed"/>'
        )
        w = A[key] * 420 / maximum
        if w:
            out.append(
                f'<rect x="19" y="{y + 10}" width="{w:.2f}" height="15" rx="3" fill="{color}"/>'
            )
    label(18, 301, f"{A['confirmed']} passed all three checks.", 20, 720)
    return "".join(out) + "</svg>\n"


def section(url):
    link = url + "/blob/main/research/treatment/lower_dose/README.md"
    groups = [
        ("checked", "Both levels measured", CHECKED),
        ("over", "Combined reading passed", OVER),
        ("repeat", "Passed the repeat check", REPEAT),
        ("skip", "Would have skipped", SKIP),
    ]
    filters = " · ".join(
        f'<a href="#dose{tag}">{label} ({len(keys)})</a>'
        for tag, label, keys in groups
        if keys
    )
    spans = "".join(f'<span id="dose{tag}"></span>' for tag, _, keys in groups if keys)
    return f"""
  <details id="lower-dose">
    <summary>{escape(S["title"])}</summary>
    <p><strong>{escape(S["lead"])}</strong> {escape(S["focus"])}</p>
    <p>We hid a reading at about a tenth of the higher drug concentration. We asked which lower tests we could skip. We could check the answer for {C["measured"]} of {C["all"]} drugs.</p>
    <p>First we checked how we scored the samples. We compared {A["n"]} drugs we could match across both analyses. The repeat check asks whether the gene change cleared the cutoff on one plate and on the rest combined.</p>
    <figure style="margin:1.1rem 0"><a href="lower-dose.svg"><img src="lower-dose.svg" width="460" height="{H}" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>These tests reuse the same samples. <a href="dose-overlap.csv">Chart data</a></figcaption></figure>
    <p><strong>Could we skip a test?</strong> We tried skipping it only when even the high end of the prediction range fell short. That would skip {C["skipped"]} of {C["measured"]} tests and miss {("one combined signal" if C["missed"] else "no combined signals")}. {escape(S["take"])}</p>
    <p>A simple estimate from the high reading had less error than either ParticleGAN run. Replacing generated inputs with measured ones changed neither top ten. We kept all missing results open.</p>
    {spans}
    <p>{filters}</p>
    <p><a href="{link}">Evidence and limits</a> · <a href="dose-levels.csv">Every medicine</a> · <a href="dose-rules.csv">All rankings</a></p>
  </details>
"""
