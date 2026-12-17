"""Verify public sponsor tables against posted trial measures and safety groups."""

from __future__ import annotations

import hashlib
import html
import re
import subprocess

from analysis_core import participants, registry, write

# Sponsor study code, PDF hash, registry hash, table numbers and PDF page positions.
# The PDF page index differs from printed numbering. Inspect the full population.
TRIALS = {
    "NCT00348309": (
        "AVA102672",
        "9016145b8bfed50047a6dfd6e48abf09150f5debcb261f21044620bda2decc6a",
        "68a7b840d2cd8d40006fe6aba0997f2a08e500acdf5bea1fed8598bfd7d910a3",
        48,
        "8.46",
        3854,
        [857, 770, 827],
        [3, 1, 2],
    ),
    "NCT00348140": (
        "AVA102670",
        "9e1a68cca121d33db486e769e18366c955f556457c1ad8e8e57667889bfb8a46",
        "424311317656a96db2335a54610af6f8630fd33e95319cd744a0b73411046592",
        48,
        "8.49",
        4072,
        [804, 718, 774],
        [10, 3, 6],
    ),
    "NCT00428090": (
        "105640",
        "6edd7e52074cefdece3d00b180d2dea23202888e3b262c2c89f429b603fb4e24",
        "9c65c828d788c2c7312bcbdd966b8635c84813e8076277dcb5fe3f2b46b66424",
        24,
        "8.47",
        3036,
        [643, 573, 621],
        [10, 3, 6],
    ),
}
MEASURES = ("DAD", "ADAS-Cog", "CDR-SB")
TABLES = ("7.27", "7.05", "7.19")
LEVELS = ("placebo", "2 mg", "8 mg", "donepezil")


def download(url):
    result = subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--location",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--max-time",
            "210",
            url,
        ],
        check=True,
        capture_output=True,
    )
    return result.stdout


def report(cache, code, digest, number):
    path = cache / (code + ".0.pdf")
    if not path.exists():
        page = "https://www.gsk-studyregister.com/trials/" + code
        text = html.unescape(html.unescape(download(page).decode()))
        if number not in text:
            raise ValueError(f"Check sponsor page {page}")
        urls = {
            u
            for u in re.findall(r'href="([^"]+)"', text)
            if u.startswith(
                "https://filehosting-v2.pharmacm.com/api/Attachment/Download?"
            )
            and "parentIdentifier=" + code + "&" in u
            and "clinical-study-report" in u
            and ".pdf" in u
        }
        (url,) = urls
        data = download(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Check updated report and table numbers")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check {code}")
    return path


def page(pdf, i):
    raw = subprocess.run(
        ["pdftotext", "-layout", "-f", str(i), "-l", str(i), str(pdf), "-"],
        capture_output=True,
        check=True,
    ).stdout
    return " ".join(raw.decode().replace("−", "-").split())


def by_arm(groups):
    labels = [g["title"].lower().replace(" ", "") for g in groups]
    assert len(groups) in (3, 4) and labels[0] == "placebo"
    for i, strength in [(1, "2mg"), (2, "8mg")]:
        assert strength in labels[i] and (
            "rsg" in labels[i] or "rosiglitazone" in labels[i]
        )
    if len(groups) == 4:
        assert "donepezil" in labels[3]
    return [g["id"] for g in groups]


def cognition(pdf, t, weeks, doc, name, ref, pos, idx):
    if weeks == 24 and name == "CDR-SB":
        name = "CIBIC+"
    data = page(pdf, pos)
    assert (
        "Intent-to-Treat Table " + ref in data
        and "cohort: full population" in data.lower()
    )
    block = data.split(f"Week {weeks} Placebo ", 1)[1]
    # Source columns are population N, visit n, LSM, SE and, for the two
    # comparisons, effect, CI, p. Keep the printed estimates before rounding.
    control = block.split("2mg RSG XR")[0].split()
    n0 = int(control[1])
    score0 = float(control[2])
    raw = doc["outcomeMeasuresModule"]["outcomeMeasures"][idx - 1]
    assert name in raw["title"] and raw["paramType"] == "LEAST_SQUARES_MEAN"
    groups = by_arm(raw["groups"])
    visit = raw["classes"][-1]
    mark = visit.get("title", "").lower()
    if name == "DAD":
        assert f"week {weeks}" in mark or f"w{weeks}" in mark
    else:
        assert "full population" in (mark + " " + raw["title"].lower())
    arms = {e["groupId"]: e for e in visit["categories"][0]["measurements"]}
    assert float(arms[groups[0]]["value"]) == score0
    for index in (1, 2):
        group = groups[index]
        match = block.split(LEVELS[index].replace(" ", "") + " RSG XR ", 1)[1]
        vals = match.replace("(", " ").replace(")", " ").replace(",", " ").split()
        n = int(vals[1])
        level = float(vals[2])
        estimate, lo, hi, p = map(float, vals[4:8])
        assert (
            float(arms[group]["value"]) == level
            and abs(level - score0 - estimate) < 0.151
        )
        if "denoms" in visit or len(raw["classes"]) == 1:
            nums = {
                row["groupId"]: int(row["value"])
                for row in visit.get("denoms", raw["denoms"])[0]["counts"]
            }
            assert (n0, n) == (nums[groups[0]], nums[group])

        def is_visit(r):
            if len(raw["classes"]) == 1:
                return True
            comment = (
                r.get("groupDescription", "") + " " + r.get("pValueComment", "")
            ).lower()
            return (
                f"week {weeks}" in comment
                if name == "DAD"
                else "full population" in comment
            )

        (reported,) = [
            r
            for r in raw["analyses"]
            if set(r["groupIds"]) == {groups[0], group} and is_visit(r)
        ]
        assert reported["ciPctValue"] == "95" and reported["ciNumSides"] == "TWO_SIDED"
        assert [estimate, lo, hi, p] == [
            float(reported[k].lstrip("="))
            for k in ("paramValue", "ciLowerLimit", "ciUpperLimit", "pValue")
        ]
        yield {
            "trial": t,
            "week": weeks,
            "outcome": name,
            "strength": LEVELS[index],
            "table": ref,
            "pdf_page": pos,
            "registry_measure": idx,
            "treated_n": n,
            "placebo_n": n0,
            "treated_change": level,
            "placebo_change": score0,
            "difference": estimate,
            "low": lo,
            "high": hi,
            "p_unadjusted": p,
        }


def extract(cache):
    people = []
    measures = []
    for t, (
        code,
        pdf_sha,
        reg_sha,
        weeks,
        tab,
        fracture_page,
        pages,
        ordinals,
    ) in TRIALS.items():
        doc = registry(cache, t, reg_sha)
        pdf = report(cache, code, pdf_sha, t)
        flow = list(participants(t, doc))
        assert [g["group"] for g in flow] == by_arm(
            doc["adverseEventsModule"]["eventGroups"]
        )
        people.extend(flow)
        for name, ref, p, idx in zip(MEASURES, TABLES, pages, ordinals, strict=True):
            measures.extend(cognition(pdf, t, weeks, doc, name, ref, p, idx))
    write("participants.csv", people)
    write("scores.csv", measures)


def safety(cache):
    subjects = []
    coverage = []
    for t, (_, _, digest, _, _, _, _, _) in TRIALS.items():
        section = registry(cache, t, digest)["adverseEventsModule"]
        group_ids = by_arm(section["eventGroups"])
        for family, pattern in (
            ("fractures", r"fractur"),
            ("falls", r"\bfall(s)?\b"),
            ("swelling", r"^oedema peripheral$"),
        ):
            for seriousness, field in (
                ("serious", "seriousEvents"),
                ("other", "otherEvents"),
            ):
                terms = [
                    r
                    for r in section.get(field, [])
                    if re.search(pattern, r["term"], re.IGNORECASE)
                ]
                for j, g in enumerate(group_ids):
                    counts_for_term = []
                    ns = set()
                    info = {
                        "trial": t,
                        "family": family,
                        "category": seriousness,
                        "strength": LEVELS[j],
                    }
                    for r in terms:
                        (data,) = [s for s in r["stats"] if s["groupId"] == g]
                        n = data["numAtRisk"]
                        count = data["numAffected"]
                        assert 0 <= count <= n
                        counts_for_term.append(count)
                        ns.add(n)
                        subjects.append(
                            dict(**info, term=r["term"], people=count, at_risk=n)
                        )
                    if terms:
                        (n,) = ns
                        low = max(counts_for_term)
                        high = min(sum(counts_for_term), n)
                    else:
                        n = low = high = ""
                    coverage.append(
                        dict(
                            **info,
                            terms=len(terms),
                            at_risk=n,
                            minimum=low,
                            maximum=high,
                        )
                    )
    write("terms.csv", subjects)
    write("bounds.csv", coverage)
    return coverage
