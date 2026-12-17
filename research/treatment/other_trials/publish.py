"""Render the trial lookup from the two comparison ledgers, with no browser API calls."""

import json
from collections import Counter, defaultdict
from html import escape as e
from pathlib import Path

from charts import read
from treatment.paired_trials import display as more_trials
from treatment.hidden_measures import display as hidden

HERE = Path(__file__).resolve().parent
STORY = json.loads((HERE / "story.json").read_text())
STATS = {
    "COUNT_OF_PARTICIPANTS": "People",
    "NUMBER": "Result",
    "LEAST_SQUARES_MEAN": "Adjusted mean",
    "MEAN": "Mean",
    "MEDIAN": "Median",
}


def load(name):
    return read("other_trials/" + name)


def group(rows, *keys):
    result = defaultdict(list)
    for r in rows:
        k = tuple(r[t] for t in keys)
        result[k[0] if len(k) == 1 else k].append(r)
    return result


def natural(s):
    return s[:1].upper() + s[1:]


def join(items):
    return " · ".join(e(v) for v in items if v)


def drug_note(row):
    key = row["key"]
    if key in hidden.WIDE:
        return hidden.note(key)
    if key not in more_trials.RESULTS and not any(
        int(row[f]) for f in ["additional", "prior", "event_groups", "followup"]
    ):
        return ""
    label = (
        "Additional trials"
        if key in more_trials.RESULTS
        else "Trials across conditions"
        if int(row["additional"])
        else "Earlier trials"
        if int(row["prior"])
        else "Safety records only"
    )
    more = e(more_trials.take(key) or STORY["tips"].get(key, ""))
    return (
        f'<span class="human-note">{more} <a href="trials.html#{key.lower()}" '
        f'aria-label="{label} for {e(row["name"])}">{label}</a></span>'
    )


def drawing():
    s = STORY
    rows = ""
    if s["bars"]:
        peak = max(n / d for _, n, d in s["bars"])
        for name, n, d in s["bars"]:
            rows += f"""<div class="pair"><div><strong>{e(name)}</strong><span>{n:,} of {d:,} <b>({100 * n / d:.1f}%)</b></span></div>
            <div class="track" aria-hidden="true"><i style="width:{93 * n / d / peak:.3f}%"></i></div></div>"""
        note = "The bars compare the percentage of people in each group."
    else:
        # Draw the two reported differences on a shared linear scale from -2 to 6.
        rows = '<div class="scale" aria-hidden="true"><span>−2</span><span>0</span><span>+2</span><span>+4</span><span>+6</span></div>'
        tests = group(load("contrasts.csv.gz"), "trial", "outcome", "groups")
        for name, key in [
            ("Adding metformin", "OG000|OG001"),
            ("Changing the lifestyle program", "OG000|OG002"),
        ]:
            (r,) = tests["NCT04221750", "27", key]
            lo, x, hi = [float(r[k]) for k in ("lower", "estimate", "upper")]
            if not (-2 <= lo <= x <= hi <= 6 and r["interval_percent"] == "95"):
                raise ValueError(key)
            cols = f"left:{(lo + 2) * 12.5}%;width:{(hi - lo) * 12.5}%"
            rows += f"""<div class="ci"><div class="ciart" aria-hidden="true"><i style="{cols}"></i><b style="left:{(x + 2) * 12.5}%"></b></div>
            <strong>{e(name)}</strong> <span>{x:+.1f} points ({lo:+.1f} to {hi:+.1f})</span></div>"""
        note = "Dots show the estimated change. Lines show 95% confidence intervals. Zero means no difference."
    return f"""<div class="plot"><h3>{e(s["caption"])}</h3>{rows}<p class="fine">{note}</p></div>"""


def outcome_row(r):
    note = join([r["section_label"], r["category_label"]])
    tag = r["n_source"]
    values = ""
    for prefix in ("with_", "control_"):
        size = r[prefix + "detail_n"]
        n = ""
        if size:
            mark = "≈ " if tag == "assumed group order in text" else ""
            n = f"<small>{mark}{e(size)} people</small>"
        values += f"<span><b>{e(r[prefix + 'value'])}</b>{n}</span>"
    return (
        f'<div class="resultline"><span>{note or "Reported value"}</span>{values}</div>'
    )


def result_block(rows):
    r = rows[0]
    n = r["trial"]
    field = join([r["time"], r["units"], STATS[r["statistic"]]])
    values = "".join(outcome_row(x) for x in rows)
    guess = any(a["n_source"] == "assumed group order in text" for a in rows)
    detail = (
        "≈ means that we inferred which group a count belongs to. " if guess else ""
    )
    caveat = (
        detail
        + "The totals for this outcome can exceed the number seen at a particular visit."
    )
    return f"""<details class="reading">
    <summary>{e(r["title"])} <span class="kind">{natural(r["type"].lower())} · {e(r["with_arm"])} vs {e(r["control_arm"])}</span></summary>
    <p>{field}</p>
    <div class="block"><div class="resultline arms"><strong>Reported groups</strong><strong>{e(r["with_arm"])}</strong><strong>{e(r["control_arm"])}</strong></div>
    {values}<div class="resultline bottom"><span>Outcome totals</span><span>{e(r["with_outcome_n"])}</span><span>{e(r["control_outcome_n"])}</span></div></div>
    <p class="fine">{caveat} {e(r["population"])}</p>
    <p><a href="{e(r["source"])}">Original outcome {int(r["outcome"])} in {n}</a></p></details>"""


def outcomes(rows):
    r = rows[0]
    pop = r["conditions"].replace(" | ", ", ")
    if r["scope"] != "other population":
        pop = r["scope"]
    title = (
        "Later follow-up"
        if r["role"] == "follow-up by assignment"
        else natural(r["question"].replace("|", ", "))
    )
    blocks = group(rows, "outcome", "with_group", "control_group")
    info = "".join(result_block(g) for g in blocks.values())
    comment = f'<p class="fine">{e(r["review"])}</p>' if r["review"] else ""
    status = (
        ""
        if r["study_status"] == "COMPLETED"
        else " · " + natural(r["study_status"].lower())
    )
    return f"""<div class="record"><p><strong>{e(title)}</strong> · {e(pop)}{e(status)} · <a href="{e(r["source"])}">{r["trial"]}</a></p>
    {comment}{info}</div>"""


def ratio(r, which, field, den):
    num, total = r[which + field], r[which + den]
    return (
        f"{int(num):,} of {int(total):,}"
        if num and total and int(total) > 0
        else "No count given"
    )


def risk_record(bundle):
    r = bundle[0]

    def line(label, data, field, den):
        cells = "".join(
            f"<span>{ratio(data, prefix, field, den)}</span>"
            for prefix in ("with_", "control_")
        )
        return f'<div class="resultline"><span>{label}</span>{cells}</div>'

    nums = ""
    if r["status"] == "paired":
        for x in bundle:
            label = e(x["term"])
            if x["term_note"]:
                label += "<small>" + e(x["term_note"]) + "</small>"
            nums += line(label, x, "affected", "at_risk")
    else:
        nums = '<p class="empty">No matching serious event term was listed. We can’t tell how many people were affected.</p>'
    nums += line("Any serious event", r, "serious", "serious_n") + line(
        "Deaths in safety table", r, "deaths", "death_n"
    )
    conditions = join([r["conditions"].replace(" | ", ", "), r["period"]])
    info = join([r["review"], r["limits"]])
    return f"""<div class="record"><p><a href="{e(r["source"])}">{r["trial"]}</a> · {conditions}</p>
    <div class="block"><div class="resultline arms"><strong>People affected</strong><strong>{e(r["with_arm"])}</strong><strong>{e(r["control_arm"])}</strong></div>
    {nums}</div><p class="fine">{info}</p></div>"""


def earlier(base, key, rows):
    if not rows:
        return ""
    links = "".join(
        f'<p><a href="{e(r["current_record"])}">{r["trial"]}</a> · {join([r["question"], r["population"]])}</p>'
        for r in rows
    )
    return f"""<details><summary>Earlier comparisons ({len(rows)})</summary><div class="record">{links}
    <p><a href="{base}/direct_trials/GUIDE.md#{key.lower()}">How we chose these groups</a></p></div></details>"""


def entry(base, med, prior, results, events, excluded):
    key = med["key"]
    note = more_trials.take(key) or STORY["tips"].get(key, "")
    if key == "CHEMBL121" and STORY["program"] == "Osteoporosis":
        note += (
            f' <a href="{base}/other_trials/SOURCE_CHECKS.md">See the two sources</a>'
        )
    if key == "CHEMBL109" and STORY["program"] == "Alzheimer’s":
        note += ' <a href="https://pubmed.ncbi.nlm.nih.gov/21810649/">Read the publication</a>'
    link = key.lower()
    pg = group(results, "trial")
    more = safety = ""
    if pg:
        n = int(med["additional"])
        count = f"{n} " + ("trial" if n == 1 else "trials")
        if int(med["followup"]):
            count += " and a follow-up"
        details = "".join(outcomes(g) for g in pg.values())
        more = f"""<details class="wider"><summary>Wider search · {count}</summary>
        <p class="fine">Each result is a group summary. See the original analysis for uncertainty, adjustments and what a higher value means.</p>{details}</details>"""
    if events:
        kind = group(events, "trial", "with_group", "control_group")
        seen = len({r["trial"] for r in events if r["status"] == "paired"})
        total = len({r["trial"] for r in events})
        flag = (
            f"matching terms in {seen} of {total}"
            if seen
            else f"no matching term in {total}"
        )
        records = "".join(risk_record(g) for g in kind.values())
        safety = f"""<details class="safety"><summary>Safety reports · {flag}</summary>
        <p class="fine">People can appear under several terms. Keep the counts separate. Unlisted events or deaths may be reported elsewhere.</p>{records}</details>"""
    warning = ""
    if excluded:
        reasons = Counter(r["status"] for r in excluded)
        explain = ", ".join(f"{v} with {k}" for k, v in reasons.items())
        warning = f'<p class="fine">Rows set aside for review · {e(explain)}</p>'
    desc = (
        "Still missing lab data"
        if med["lab"] == "Too little data"
        else "Lab result varies by study"
        if med["lab"] == "Depends on the study"
        else "Fell short in our lab screen"
    )
    note = f'<p class="take">{note}</p>' if note else ""
    return f"""<section class="medicine" id="{link}">
    <h3>{e(natural(med["name"]))}</h3>
    <p class="fine"><a href="index.html#drug-{key}">{desc}</a> · <a href="#find">Back to list</a></p>
    {note}{warning}{hidden.extra(key)}{more_trials.extra(key)}{more}{earlier(base, key, prior)}{safety}</section>"""


def page(url, lab_now=None):
    base = url + "/blob/main/research/treatment"
    meds = load("medicines.csv")
    old = group(
        [r for r in read("direct_trials/comparisons.csv") if r["counted"] == "1"], "key"
    )
    outcomes = load("pairs.csv.gz")
    pairs = group([r for r in outcomes if r["status"] == "paired"], "key")
    excluded = group(
        [r for r in outcomes if r["status"].startswith("conflicting")], "key"
    )
    risks = group(load("event_pairs.csv"), "key")
    index = []
    articles = []
    lookup = set()
    for med in sorted(meds, key=lambda x: x["name"].casefold()):
        k = med["key"]
        if not (old[k] or pairs[k] or risks[k] or k in more_trials.RESULTS or k in hidden.WIDE):
            continue
        for f, rs in (
            ("prior", old[k]),
            ("event_groups", risks[k]),
            ("additional", [a for a in pairs[k] if a["role"] == "one ingredient"]),
            ("followup", [a for a in pairs[k] if a["role"] != "one ingredient"]),
        ):
            if {r["trial"] for r in rs} != set(med[f + "_ids"].split("|")) - {""}:
                raise ValueError((k, f))
        if k in lookup or not drug_note(med):
            raise ValueError(k)
        lookup.add(k)
        index.append(f'<li><a href="#{k.lower()}">{e(natural(med["name"]))}</a></li>')
        articles.append(entry(base, med, old[k], pairs[k], risks[k], excluded[k]))
    s = STORY
    if not set(s["tips"]).issubset(lookup):
        raise ValueError("Missing story")
    gap = next(x for x in load("coverage.csv") if x["group"] == "Too little data")
    # Drug-form corrections are a second pass. Keep the trial ledger frozen.
    forms = {r["key"]: r for r in read("available_peaks/adjustments.csv")}
    if lab_now is None:
        lab_now = {k: f["current"] for k,f in forms.items()}
    if lab_now.keys() != forms.keys():
        raise ValueError("Missing current lab results")
    gaps_now = sum(v == "Too little data" for v in lab_now.values())
    for drug in meds:
        f = forms[drug["key"]]
        if f["old"] != drug["lab"] or (lab_now[drug["key"]] != drug["lab"] and any(
            int(drug[stage]) for stage in ("prior", "titles", "eligible_events")
        )):
            raise ValueError("Review trials against new lab results")

    if str(gaps_now) != more_trials.GAP["n"] or gap["combined"] != more_trials.GAP["earlier"]:
        raise ValueError("Trial coverage needs a new count")
    view = "#" + s["key"].lower()
    if s["key"] == "CHEMBL121":
        view = base + "/other_trials/SOURCE_CHECKS.md"
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(s["program"])} trial comparisons · DiffLab</title>
<link rel="icon" href="brand/favicon-32.png">
<link rel="stylesheet" href="brand/tokens.css">
<link rel="stylesheet" href="brand/fonts.css">
<link rel="stylesheet" href="research.css">
<style>{(HERE / "trials.css").read_text()}</style>
</head>
<body>
<a class="skip" href="#find">Skip to medicine list</a>
<header><div class="wrap mast">
<a class="brand" href="https://difflab.ai/" aria-label="DiffLab home"><img src="brand/lockup-dark.png" alt="difflab.ai"></a>
<nav class="programs" aria-label="Trial page"><a href="index.html">{e(s["program"])} report</a><a href="#find">Find a medicine</a></nav>
</div></header>
<main>
<div class="intro"><div class="wrap">
<p class="tag">{e(s["program"])} · Trials in people</p>
<h1>{e(more_trials.STORY["title"])}</h1>
<p class="verdict"><strong>{e(more_trials.STORY["lead"])}</strong> {e(more_trials.STORY["why"])}</p>
<p><a href="#find">Find a medicine</a> · <a href="{base}/paired_trials/README.md">Our review and sources</a></p>
</div></div>
<div class="wrap">
{more_trials.headline(base)}
<details><summary>Earlier comparison · {e(s["focus"])}</summary>
<section class="story"><div><h2>{e(s["focus"])}</h2>
<p>{e(s["context"])}</p></div>
{drawing()}
<div><p>{e(s["detail"])} <a href="{e(s["source"])}">{e(s["sourceTitle"])}</a></p></div>
</section>
<p class="lesson">{e(s["after"])} <a href="{view}">{e(s["keyLink"])}</a></p>
</details>
<section id="find" class="find"><h2>Find a medicine</h2>
<p><strong>{e(hidden.STORY["lead"])}</strong> {e(hidden.STORY["intro"])}</p>
<p>Open a name, then “Inside the results tables” for the latest search. The main count includes trials in other conditions. We count narrower measures and mixed groups separately. <a href="index.html#recovered-trials">Check the uncertainty</a> · <a href="{base}/hidden_measures/README.md">How we counted</a></p>
<details><summary>What did our first searches find?</summary>{more_trials.comparisons()}</details>
<p>This list includes medicines from the rest of our screen and studies with safety reports only. Open a name to check who took part and which treatment changed.</p>
<details class="help"><summary>How to read the comparisons</summary>
<p><strong>Additional trials.</strong> We searched beyond the parallel label. Some trials had the same people try each treatment. Others tested several changes together. We matched the other assigned treatments and show the drug first. The numbers can still differ because of timing or who finished.</p>
<p><strong>Wider search.</strong> We looked for relevant measurements in trials of any condition. We compared groups within the same trial that differed by one ingredient. Each table keeps the drug first, even if the registry listed placebo first.</p>
<p><strong>Earlier comparisons.</strong> These came from our initial search. Some measured symptoms, side effects or lab values.</p>
<p><strong>Safety reports.</strong> We read the serious events in large trials separately. A missing term is unknown. A zero means someone explicitly reported zero for that term.</p>
<p>Different visits, groups, scales and studies can include the same people. Don’t add the counts, rank medicines by these numbers or infer that an effect in one disease applies to another. This review is for research decisions. <a href="{base}/other_trials/REPLAY.md">How we checked the data</a></p></details>
<ul class="directory">{"".join(index)}</ul>
</section>
<section class="records"><h2>Trial records</h2>
{"".join(articles)}
</section></div>
</main>
<footer><div class="wrap"><span>DiffLab · Registry snapshots of 15 and 16 December 2026</span>
<a href="{base}/paired_trials/README.md">Additional trials</a> · <a href="{base}/other_trials/README.md">Parallel studies</a>
<a href="https://clinicaltrials.gov/terms-conditions">ClinicalTrials.gov terms</a>
<a href="index.html">Back to report</a></div></footer>
</body></html>
"""
