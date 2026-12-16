"""Build the readable cell-screen comparison and validate the medicine filters."""

from html import escape

from charts import ACCENT, INK, MUTED, Chart, box, read, text

LOOKUP = {r["key"]: r for r in read("cell_checks/lookup.csv")}
GAPS = {k for k, r in LOOKUP.items() if r["gap"] == "1"}
RANGE = {k for k, r in LOOKUP.items() if r["in_range"] == "1"}
SIGNALS = {k for k, r in LOOKUP.items() if r["signal"] == "1"}
WARNINGS = {k for k, r in LOOKUP.items() if r["warning_in_range"] == "1"}
GAP_RANGE = GAPS & RANGE
CONTENTS = read("cell_checks/cells.csv")
PRESTWICK = any(r["panel"] == "Prestwick" for r in CONTENTS)
BONE = any(r["panel"] == "Epigenetic" for r in CONTENTS)


def note(k):
    if k not in LOOKUP:
        return ""
    msg = LOOKUP[k]["note"]
    return (
        '<span class="human-note"><a href="#cell-checks">Separate cell tests</a> '
        + escape(msg)
        + "</span>"
    )


def check(rows):
    current = {r["key"]: r["name"] for r in rows}
    if any(
        current[k] != r["name"] or r["signal_in_range"] != "0"
        for k, r in LOOKUP.items()
    ):
        raise ValueError("Update the separate cell tests")


def chart():
    if PRESTWICK:
        columns = ("Medicine", "Repeat", "Larger clusters")
        title = "Did the airway growth signal repeat?"
        sub = "Five medicines cleared the first test in both donors."
        measured = [
            r
            for r in CONTENTS
            if r["panel"] == "Prestwick"
            and r["key"] in SIGNALS
            and r["outcome"] == "pass"
        ]
        convert = {"1": "Yes", "0": "No", "": "No result"}
        rows = [
            (
                r["name"].capitalize(),
                convert[r["repurchase"]],
                convert[r["sphere_area"]],
            )
            for r in sorted(
                measured,
                key=lambda r: (
                    -int(r["repurchase"]),
                    -int(r["sphere_area"] or 0),
                    r["name"],
                ),
            )
        ]
        if len(rows) != 5 or rows[0][0] != "Leflunomide":
            raise ValueError("changed airway results")
        foot = "Cluster size cannot tell us how well a lung works."
        second, third = 245, 422
    elif BONE:
        columns = ("Medicine", "Marker", "Cell activity")
        title = "Did the bone cells stay active?"
        sub = "Compared with untreated cells, set at 100%."
        measured = [
            r for r in CONTENTS if r["panel"] == "Epigenetic" and r["key"] in LOOKUP
        ]
        rows = [
            (
                r["name"].capitalize(),
                f"{float(r['alp']):.0%}" if r["alp"] else "Missing",
                f"{min(float(r['mts0']), float(r['mts14'])):.0%}",
            )
            for r in sorted(measured, key=lambda r: r["name"])
        ]
        if len(rows) != 4:
            raise ValueError("changed bone comparisons")
        foot = "We used the lower of two cell activity readings."
        second, third = 253, 429
    else:
        names = {"Tau": "Tau", "Amyloid": "Amyloid", "Glia": "Cell counts"}
        columns = ("Medicine", "Signal", "Lab ÷ blood")
        title = "How high was the lab level?"
        sub = "All five were above the free drug estimate in blood."
        measured = [
            r
            for r in read("cell_checks/comparison.csv")
            if r["listed"] == "1" and r["outcome"] == "pass"
        ]

        def ratio(r):
            return float(r["dose_uM"]) / float(r["high_peak"])

        rows = [
            (r["name"].capitalize(), names[r["panel"]], f"{ratio(r):,.0f}×")
            for r in sorted(measured, key=ratio)
        ]
        if len(rows) != 5 or min(map(ratio, measured)) < 170:
            raise ValueError("changed exposure results")
        foot = "A value of 1× would match the blood estimate."
        second, third = 269, 448
    marks = [
        text(20, 110, columns[0], size=20, weight=700),
        text(second, 110, columns[1], size=20, weight=700, anchor="middle"),
        text(third, 110, columns[2], size=20, weight=700, anchor="middle"),
    ]
    for i, (name, first, last) in enumerate(rows):
        y = 144 + i * 45
        marks.extend(
            [
                box(12, y - 24, 516, 41, "#ffffff" if i % 2 == 0 else "#e5eef6", 5),
                text(20, y + 3, name, size=21, weight=600),
            ]
        )
        for x, val in ((second, first), (third, last)):
            caution = (
                not PRESTWICK
                and x == third
                and (not BONE or float(val.rstrip("%")) < 80)
            )
            color = (
                ACCENT
                if caution or val == "No"
                else MUTED
                if val in ("No result", "Missing")
                else INK
            )
            marks.append(
                text(
                    x,
                    y + 3,
                    val,
                    size=21,
                    fill=color,
                    weight=700 if val == "Yes" or caution else 400,
                    anchor="middle",
                )
            )
    marks.append(text(20, y + 54, foot, size=18, fill=MUTED))
    return Chart(
        title,
        sub,
        columns,
        rows,
        marks,
        y + 73,
        "research/treatment/cell_checks/README.md",
    )


def filters():
    opts = [
        ("cellgap", "Separate cell test for a gap", GAPS),
        ("cellfit", "Cell test in range for a gap", GAP_RANGE),
        ("cellsignal", "Met a separate cell target", SIGNALS),
        ("cellwarning", "Warning in range", WARNINGS),
        ("celltested", "All separate cell tests", LOOKUP),
    ]
    return (
        '<optgroup label="Separate cell tests">'
        + "".join(
            f'<option value="{code}">{label} ({len(data)})</option>'
            for code, label, data in opts
            if data
        )
        + "</optgroup>"
    )


def attrs(key):
    return f'data-cellgap="{int(key in GAPS)}" data-cellfit="{int(key in GAP_RANGE)}" data-cellsignal="{int(key in SIGNALS)}" data-cellwarning="{int(key in WARNINGS)}" data-celltested="{int(key in LOOKUP)}" '


def section(url):
    if PRESTWICK:
        first = "Of 200 medicines with gaps, 14 had an airway test within the blood estimate. None increased the growth signal enough in both donors at that level."
        decision = "Leflunomide also gave larger cell clusters on a separate test. After oral use, most of the drug in blood is a different compound. We cannot tell whether it would help people breathe."
        alt = "Of the five medicines that first passed, three repeated. Of those three, only leflunomide also gave larger airway cell clusters."
    elif BONE:
        first = "Azacitidine and decitabine cleared both checks in bone-forming cells. We lack the concentration for azacitidine. Decitabine was tested at nearly four times the blood estimate."
        decision = "Gemcitabine raised the bone marker most. Cell activity fell below our 80% minimum. Another test covered two medicines with missing data but measured the marker alone."
        alt = "Of four medicines, azacitidine and decitabine met both targets. Gemcitabine and valproic acid missed the 80% cell activity cutoff."
    else:
        first = "We found separate cell tests for 143 medicines with gaps. Only 18 had a test within the blood estimate. None met the target at those levels."
        decision = "Five medicines showed a favorable result at much higher levels. Among 175 compounds in both human nerve cell studies, none passed both tests. The studies did not measure memory."
        alt = "The five favorable results used levels roughly 179 to 4,000 times the estimated blood peak."
    return f"""
  <details id="cell-checks">
    <summary>Did other cell tests find a lead?</summary>
    <div class="data-plan">
      <div>
        <p><strong>None met a cell target within the blood estimates.</strong> {first}</p>
        <p>{decision}</p>
        <p>These tests give us other evidence for {len(LOOKUP)} medicines. They leave the original gene test results unchanged.</p>
      </div>
      <img src="cell-tests.svg" alt="{alt}">
    </div>
    <p><a href="#cell-results">Find these medicines</a> · <a href="{url}/blob/main/research/treatment/cell_checks/README.md">Read the comparison</a> · <a href="cell-results.csv" download>One row per medicine (CSV)</a> · <a href="cell-tests.csv" download>All measurements (CSV)</a> · <a href="cell-links.csv" download>Gene and blood comparisons (CSV)</a></p>
  </details>"""
