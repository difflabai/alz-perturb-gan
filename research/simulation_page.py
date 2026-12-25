"""Build the simulation explorer from aggregate results. No scientific stack needed."""

import csv
import gzip
import json
import re
from functools import cache
from html import escape
from pathlib import Path
from posixpath import normpath
from string import Template

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
DATA = HERE / "treatment/simulation"
STEPS = ("small", "particles", "large")


def rows(path):
    with (DATA / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def display_name(name):
    return (
        "Penicillin V"
        if name.lower() == "penicillin v"
        else name[:1].upper() + name[1:]
    )


@cache
def lookup():
    return {row["id"]: row["name"] for row in records()}


def medicine_link(key):
    name = lookup().get(key)
    if name is None:
        return ""
    if not re.fullmatch("CHEMBL[0-9]+", key):
        raise ValueError("Invalid medicine key")
    return (
        f'<br><a href="simulation.html?drug={key}#explore"'
        f' aria-label="Simulation for {escape(name)}">Simulation</a>'
    )


def model_pairs(names):
    phases = []
    for side in ("high", "low"):
        runs = {}
        with gzip.open(
            DATA / "levels" / side / "runs.csv.gz", "rt", encoding="utf8", newline=""
        ) as stream:
            for r in csv.DictReader(stream):
                key = r["key"], r["fold"], int(r["seed"])
                if key in runs:
                    raise ValueError("Repeated drug and fit")
                runs[key] = {k: float(r[k]) for k in STEPS}
        phases.append(runs)
    high, low = phases
    if high.keys() != low.keys():
        raise ValueError("Unpaired drug or fit")
    pairs = {name: [] for name in names}
    for key in sorted(high):
        name, fold, seed = key
        pairs[name].append(
            {
                "fold": fold,
                "seed": seed,
                **{k: [high[key][k], low[key][k]] for k in STEPS},
            }
        )
    if any(len(runs) != 6 for runs in pairs.values()):
        raise ValueError("Expected six paired models")
    return pairs


def records():
    data = rows("levels/paired.csv")
    receipt = json.loads((DATA / "levels/decision.json").read_text())
    if len(data) != receipt["eligible"] or len({r["inchikey"] for r in data}) != len(
        data
    ):
        raise ValueError("Different simulation panel")
    checks = {r["key"]: r for r in rows("levels/consistency.csv")}
    if len(checks) != len(data):
        raise ValueError("Different model agreement panel")
    models = model_pairs(checks)
    out = []
    for row in data:
        check = checks[row["key"]]
        if check["inchikey"] != row["inchikey"]:
            raise ValueError("Medicine changed between runs")
        effects = {k: [float(row["high_" + k]), float(row["low_" + k])] for k in STEPS}
        higher, lower = effects["particles"]
        both = min(higher, lower) > 0
        if both != (row["closer_both"] == "True"):
            raise ValueError("Inconsistent direction")
        out.append(
            {
                "id": row["key"],
                "name": display_name(row["name"]),
                "levels": [row["high"], row["low"]],
                "values": effects,
                "runs": models[row["key"]],
                "fits": {k: int(check[k + "_fits"]) for k in STEPS},
                "average": check["mean_both"] == "True",
                "rank": int(row["high_particles_rank"]),
                "control": int(row["high_mean_rank"]),
                "growth": {
                    "clear": "No warning in the growth screen",
                    "unknown": "Growth data incomplete",
                    "warning": "Cell growth warning",
                }[row["growth_check"]],
                "hold": row["identity_hold"] == "True",
                "match": row["rna_agreement"] == "True",
            }
        )
    return out


def fmt(value):
    if value == 0:
        return "0%"
    return f"{value:+.4f}%".replace("-", "−")


def counts(data, step):
    scores = [r["values"][step] for r in data]
    return (
        sum(a > 0 for a, b in scores),
        sum(b > 0 for a, b in scores),
        sum(min(a, b) > 0 for a, b in scores),
    )


def totals(data):
    values = counts(data, "particles")
    return "".join(
        f'<div><dt>{name}</dt><dd id="{key}">{n}<small> / {len(data)}</small></dd></div>'
        for name, key, n in zip(
            ("Higher level", "Lower level", "At both levels"),
            ("high-count", "low-count", "both-count"),
            values,
            strict=True,
        )
    )


def static_table(data):
    # Browsable in script-free clients, including all three step sizes.
    result = []
    for r in data:
        values = "".join(
            f"<td>{fmt(a)}<br>{fmt(b)}<br><small>{r['fits'][k]} of 6</small></td>"
            for k, (a, b) in r["values"].items()
        )
        result.append(f'<tr><th scope="row">{escape(r["name"])}</th>{values}</tr>')
    return "".join(result)


def laboratory():
    data = rows("comparison/assay.csv")
    names = []
    for r in data:
        name = escape(display_name(r["medicine"]))
        outcome = "Yes" if r["hit"] == "True" else "No"
        a, b = r["predicted_particles_rank"], r["measured_particles_rank"]
        names.append(
            f'<tr><th scope="row">{name}</th><td>{a}</td><td>{b}</td><td>{outcome}</td></tr>'
        )
    return len(data), "".join(names)


def article(markdown, render):
    def adjust(match):
        path = match[1]
        if path.startswith(("#", "https://")):
            return match[0]
        return "](" + normpath("research/treatment/simulation/" + path) + ")"

    return render(re.sub(r"\]\(([^)]+)\)", adjust, markdown)).strip()


def pages(render, repo, nav):
    note = (DATA / "README.md").read_text().strip()
    intro, *blocks = note.split("\n## ")
    title, method, headline, _ = intro.split("\n\n")
    sections = {}
    keys = ["explained", "checks", "shortlist", "misses", "next-test"]
    titles = [
        "How did we simulate a medicine?",
        "Did the three picks hold up?",
        "Our first test used chemical structures",
        "What changed with measured responses?",
        "What would change our decision?",
    ]
    for block, key, text in zip(blocks, keys, titles, strict=True):
        _, content = block.split("\n\n", 1)
        sections[key.replace("-", "_")] = (
            f'<section id="{key}"><h2>{text}</h2>{article(content, render)}</section>'
        )
    data = records()
    focus = {
        "alz-perturb-gan": "pazopanib",
        "copd-perturb-gan": "imatinib",
        "osteoporosis-perturb-gan": "duvelisib",
    }[repo.split("/")[-1]]
    active = next(row for row in data if row["name"].casefold() == focus)
    options = []
    for r in sorted(data, key=lambda x: x["name"].casefold()):
        selected = " selected" if r == active else ""
        options.append(
            f'<option value="{escape(r["id"])}"{selected}>{escape(r["name"])}</option>'
        )
    n, screen = laboratory()
    template = Template((HERE / "simulation.html").read_text())
    page = template.substitute(
        title=escape(title[2:]),
        target=escape(
            {
                "alz-perturb-gan": "brain cells from people without Alzheimer’s",
                "copd-perturb-gan": "lung tissue from former smokers without COPD",
                "osteoporosis-perturb-gan": "an earlier stage in the development of cells that break down bone",
            }[repo.split("/")[-1]]
        ),
        method=escape(method),
        headline=article(headline, render),
        nav=nav,
        repo=repo,
        counts=totals(data),
        total=len(data),
        static_table=static_table(data),
        options="".join(options),
        selected=escape(active["id"]),
        payload=json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c"),
        lab_count=n,
        screen=screen,
        **sections,
    )
    return {
        DOCS / "simulation.html": page,
        DOCS / "simulation-levels.csv": (DATA / "levels/paired.csv").read_text(),
        DOCS / "simulation-fits.csv": (DATA / "levels/consistency.csv").read_text(),
        DOCS / "simulation-screen.csv": (DATA / "comparison/assay.csv").read_text(),
    }
