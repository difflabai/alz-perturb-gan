"""Extract a second reported measurement for exactly the prespecified trial comparison."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_fit as run
    from linked_fit import HERE, OUT, publish, read, stamp
require_local(run)
DAILY = HERE / "everyday"
LUNG = False
FILES = [
    DAILY / "reports.csv",
    DAILY / "results.csv",
    HERE / "everyday_choices.csv",
    OUT / "review.csv",
]
LITRES = {"liter", "liters", "litre", "litres", "l", "liters (l)"}


def indexed(rows, key, col):
    (v,) = [r for r in rows if r[key] == col]
    return v


def value(u, index, label):
    g = indexed(u["groups"], "id", index)
    if g["title"] != label:
        raise ValueError(f"Different group for {index}")
    row = indexed(u["denoms"][0]["counts"], "groupId", index)
    return int(row["value"])


def cell(u, offset, a):
    if u.get("paramType") not in ("MEAN", "LEAST_SQUARES_MEAN"):
        raise ValueError("Outcome is not a mean")
    rows = [(k, l) for k in u["classes"] for l in k.get("categories", [])]
    if not 1 <= offset <= len(rows):
        raise ValueError("Missing time or subgroup")
    first, z = rows[offset - 1]
    label = " ".join(v.get("title", "") for v in [first, z]).strip()

    def arm(g, name):
        n = value(u, g, name)
        r = indexed(z["measurements"], "groupId", g)
        return float(r["value"]), n

    x, n = arm(a.active_id, a.active)
    y, m = arm(a.control_id, a.control)
    if min(n, m) <= 0 or not np.isfinite([x, y]).all() or a.active_id == a.control_id:
        raise ValueError("Invalid contrast")
    return x, y, n, m, label


def scales(m, q, r):
    if LUNG:
        if r.y_range != "100" or r.x_range != "0":
            raise ValueError("FEV1 is unbounded")
        unit = m["unitOfMeasure"].lower()
        if unit in LITRES:
            scale = 1000
        elif unit in {"ml", "millilitre(ml)"}:
            scale = 1
        else:
            raise ValueError("Unclear lung volume")
        if not re.search(
            r"fev\s*1|forced expiratory volume", m["title"], re.IGNORECASE
        ):
            raise ValueError("Check spirometry")
        return scale, -1
    for e, maximum, name in ((m, r.x_range, "cognition"), (q, r.y_range, "function")):
        label = e["title"] + " " + e.get("description", "")
        if not re.search(r"\b" + maximum + r"\b", label):
            raise ValueError("Missing range for " + name)
        if not re.search(
            "ADAS|assessment scale"
            if name == "cognition"
            else "ADCS|activities of daily living|cooperative study",
            label,
            re.IGNORECASE,
        ):
            raise ValueError("Check measure")
    return -100 / int(r.x_range), 100 / int(r.y_range)


def extract(cache, a, r, choice, ref):
    fn = cache / "outcomes" / (r.trial + ".json")
    if stamp(fn) != ref.outcomes_sha256:
        raise ValueError("Different data version " + a.trial)
    obj = json.loads(fn.read_bytes())
    if obj["protocolSection"]["identificationModule"]["nctId"] != a.trial:
        raise ValueError("Mismatched trial")
    ms = obj["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
    m = ms[int(r.effect) - 1]
    q = ms[int(choice.result) - 1]
    xa, xb, na, nb, row = cell(m, int(r.record), a)
    ya, yb, nc, nd, daily = cell(q, int(choice.row), a)
    np.testing.assert_allclose(
        [ya, yb, ya - yb],
        np.array([a.active_value, a.control_value, a.arm_difference], dtype=float),
        atol=1e-10,
        rtol=1e-10,
    )
    if daily != a.row_label or q["title"] != a.measure:
        raise ValueError("Daily result changed")
    scale, direction = scales(m, q, r)
    x = (xa - xb) * scale
    y = (ya - yb) * direction
    if (
        not LUNG
        and max(abs(x), abs(y)) > 100
        or LUNG
        and (abs(x) > 2000 or abs(y) > 100)
    ):
        raise ValueError("Impossible difference")
    return {
        "trial": r.trial,
        "key": a.parent,
        "drug": a.drug,
        "x": x,
        "y": y,
        "active": a.active,
        "control": a.control,
        "visit": r.visit,
        "measure": m["title"],
        "time": m.get("timeFrame", ""),
        "label": row,
        "units": m["unitOfMeasure"],
        "stat": m["paramType"],
        "x_active": xa,
        "x_control": xb,
        "x_active_n": na,
        "x_control_n": nb,
        "y_measure": a.measure,
        "y_label": daily,
        "y_time": q.get("timeFrame", ""),
        "y_stat": q["paramType"],
        "y_active": ya,
        "y_control": yb,
        "y_active_n": nc,
        "y_control_n": nd,
        "scale_x": scale,
        "scale_y": direction,
        "version": "FEV1-SGRQ" if LUNG else r.x_range + "-" + r.y_range,
        "registry": a.registry,
    }


def build(cache, check):
    parts = [pd.read_csv(p, keep_default_na=False, dtype=str) for p in FILES]
    refs, _daily, rules, review = parts
    if any(
        not t.trial.is_unique or set(t.trial) != set(review.trial) for t in parts
    ) or not set(review.status) == {"retain", "skip"}:
        raise ValueError("Coverage")
    numbers = read(DAILY / "results.csv")

    def index(frame):
        return {x.trial: x for x in frame.itertuples()}

    trials, choices, receipts = map(index, (numbers, rules, refs))
    rows = []
    for r in review.itertuples():
        a = trials[r.trial]
        if r.drug != a.drug:
            raise ValueError("Wrong treatment")
        if r.status == "skip":
            if not r.comment or r.effect or r.record:
                raise ValueError("Unexplained missing result")
            continue
        if (
            not a.parent.startswith("CHEMBL")
            or not r.visit
            or a.unit != ("points" if LUNG else "ADL")
        ):
            raise ValueError("Wrong outcome")
        try:
            rows.append(extract(cache, a, r, choices[r.trial], receipts[r.trial]))
        except Exception as e:
            raise ValueError(r.trial) from e
    pairs = pd.DataFrame(rows)
    if len(pairs) != (47 if LUNG else 41):
        raise ValueError("Unexpected number of pairs")
    publish(OUT / "pairs.csv", pairs, check)
    publish(
        OUT / "input.json",
        {
            "inputs": {str(f.relative_to(HERE)): stamp(f) for f in FILES},
            "summary_source": "ClinicalTrials.gov",
            "trials": len(review),
            "pairs": len(pairs),
            "drugs": pairs.key.nunique(),
        },
        check,
    )
    run.panel()
    print(
        "Paired", len(pairs), "trials testing", pairs.key.nunique(), "distinct parents"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.folder, args.check)
