"""FREEDOM denominators from FDA review 125320, PDF pages 181–183, Tables 3.2–3.7.

Compare the same event counts on the trial, FDA and randomized bases. Extreme
assignments cover *only* extra exclusions relative to the indicated analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from appraise import arms, index
from counts import bounds, risk
from registry import HERE, check, read_csv, save_csv

SOURCE = "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2010/125320s000statr.pdf#page=181"
SHA256 = "06121cd8d13062ac44b35cc326ebbede786375da3380241ca75d0496d651354b"


def compare(records):
    rand = (3933, 3935)
    removed = (31, 29)
    untreated = (23, 23)
    kept = tuple(n - d for n, d in zip(rand, removed))
    dosed = tuple(n - d for n, d in zip(kept, untreated))
    check(kept == (3902, 3906) and dosed == (3879, 3883), "FDA population accounting")
    # Participants with non-missing radiographs. The primary analysis used LOCF.
    assessable = (3702, 3691)
    _, p, _, q = arms(records["freedom", "incomplete"])
    check((p, q) == kept, "Unexpected trial denominator")
    _, p, _, q = arms(records["freedom", "serious"])
    # Seven control participants exposed to denosumab. Safety is as treated.
    check((p - 7, q + 7) == dosed, "Safety crossover accounting")
    for k, x, y, table in [
        ("hip", 26, 43, "3.6"),
        ("nonvertebral", 238, 293, "3.5"),
        ("spine", 86, 264, "3.3"),
    ]:
        fn, fm = assessable if k == "spine" else dosed
        n, m = assessable if k == "spine" else kept
        check(arms(records["freedom", k]) == (x, n, y, m), "FDA vs trial counts")
        for basis, u, v in [("registry", n, m), ("fda", fn, fm)]:
            lo, hi = bounds(x, u, y, v, *rand)
            # Number of additional treatment events to reach a nonnegative
            # difference if no extra placebo cases. A ceiling using integers.
            tipping = max(0, (y * rand[0] + rand[1] - 1) // rand[1] - x)
            yield {
                "endpoint": k,
                "basis": basis,
                "fda_table": table,
                **risk(x, u, y, v),
                "randomized_treated": rand[0],
                "randomized_control": rand[1],
                "excluded_treated": rand[0] - u,
                "excluded_control": rand[1] - v,
                "exclusion_min_pp": lo,
                "exclusion_max_pp": hi,
                "extra_treated_events_to_erase_point_if_no_extra_control": tipping,
                "possible_with_excluded_only": int(tipping <= rand[0] - u),
            }


def run(folder):
    records = index(read_csv(folder / "records.csv"))
    save_csv(folder / "freedom.csv", list(compare(records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    run(p.parse_args().tables)
