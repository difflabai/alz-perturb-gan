"""Build a per-medicine index of human studies and changes in lab coverage."""

import argparse
from collections import defaultdict

from mapping import HERE, ROOT, STUDY, read

TITLE = {"copd": "COPD", "osteo": "osteoporosis", "alz": "Alzheimer’s disease"}[STUDY]


def details():
    panel = read(ROOT / "common_levels/current.csv")
    notes = {r["key"]: r["summary"] for r in read(HERE / "notes.csv")}
    other = {
        r["key"]: r
        for r in read(HERE / "alternatives.csv")
        if r["pair_at"] in {"first", "second"}
    }
    links = defaultdict(list)
    for r in read(HERE / "protocols.csv"):
        if r["included"] == "1":
            links[r["key"]].append(r)
    reviewed = {r["trial"] for r in read(HERE / "sources.csv")}
    assert set(notes) | set(other) | set(links) <= {r["key"] for r in panel}
    yield f"# Study links and blood estimates for {TITLE}"
    yield "A link means a medicine appears in a randomized parallel study with posted results. It can be part of a combination or given in both groups. A link alone tells us nothing about benefit. “Reviewed” marks the records we examined here. Lab results follow the original blood estimate."
    yield "[What we found](README.md) · [All linked protocols](protocols.csv) · [Both blood sources](alternatives.csv) · [How we matched](REPLAY.md)"
    for entry in panel:
        k = entry["key"]
        if k not in links and k not in notes and k not in other:
            continue
        yield f"## {k}"
        yield f"**{entry['name'].capitalize()}** · {entry['result']} in the lab. {entry['reason']}"
        if k in notes:
            yield notes[k] + " [What this tells us](README.md)"
        if k in other:
            d = other[k]
            yes = "first" if d["pair_at"] == "first" else "second"
            yield f"Only the {yes} estimate allows a comparison. The two gene readings together fall short there. The estimated free blood peaks are {float(d['primary']):.4g} µM (first) and {float(d['alternative']):.4g} µM (second). [Compare sources](alternatives.csv)"
        rows = sorted(links[k], key=lambda r: (r["trial"] not in reviewed, r["trial"]))
        if rows:
            parts = []
            for r in rows:
                nct = r["trial"]
                suffix = " · reviewed" if nct in reviewed else ""
                parts.append(f"- [{nct}]({r['registry']}?tab=results){suffix}")
            yield "\n".join(parts)
        else:
            yield "No matching randomized parallel results in this disease snapshot."


def render():
    return "\n\n".join(details()) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out = HERE / "LINKS.md"
    if p.parse_args().check:
        if out.read_text() != render():
            raise ValueError("Stale study links")
    else:
        out.write_text(render(), encoding="utf-8")
