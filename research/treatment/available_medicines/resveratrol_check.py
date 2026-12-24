"""Sensitivity to missing daily-function scores, choice of summary, harms and exposure."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import isclose, isfinite, sqrt
from pathlib import Path

import adverse
import appraise
import counts
import extract
from adverse import DEST
from registry import HERE, check, read_csv, save_csv

LIMIT = 78
SIDES = ("treated", "control")
T101 = 1.983731002885281  # 0.975 quantile, checked separately against scipy.stats.t


@dataclass(frozen=True)
class Arm:
    n: int
    seen: int
    start: float
    start_sd: float
    end: float
    end_sd: float
    change: float
    change_sd: float
    died: int

    def __post_init__(self):
        check(
            2 <= self.seen <= self.n and 0 <= self.died <= self.n - self.seen,
            "Scenarios require deaths among those missing",
        )
        check(
            0 <= self.start <= LIMIT
            and 0 <= self.end <= LIMIT
            and isclose(self.end - self.start, self.change, abs_tol=1e-7),
            "Scenario requires compatible displayed means",
        )
        for x in (self.start_sd, self.end_sd, self.change_sd):
            check(isfinite(x) and x > 0, "Invalid SD")

    @property
    def missing(self):
        return self.n - self.seen

    def hypothetical(self, extra_loss):
        """For the sensitivity calculation only. All unobserved change scores are hypothetical."""
        change = self.change - extra_loss
        check(-LIMIT <= change <= LIMIT, "Impossible change")
        return self.change - self.missing / self.n * extra_loss

    def final(self, missing_survivor_mean, death_as_zero):
        """Composite score includes zero utility for death. Survivor score excludes deaths entirely."""
        check(0 <= missing_survivor_mean <= LIMIT, "Invalid final score")
        total = (
            self.seen * self.end + (self.missing - self.died) * missing_survivor_mean
        )
        return total / (self.n if death_as_zero else self.n - self.died)

    def conditional_sd(self, missing_sd):
        """Mean at baseline among those missing fixed to the full arm mean."""
        if missing_sd is None:
            return self.start_sd
        check(
            self.missing >= 2 and isfinite(missing_sd) and missing_sd >= 0,
            "Missing group SD",
        )
        # Greatest possible sum of squared deviations of missing baseline scores with given mean.
        # At most one interior score is needed to maximize a convex function on this box.
        top, rest = divmod(self.missing * self.start, LIMIT)
        cap = top * LIMIT**2 + rest**2 - self.missing * self.start**2
        part = (self.missing - 1) * missing_sd**2
        check(part <= cap + 1e-9, "Missing variance outside scale support")
        left = (self.n - 1) * self.start_sd**2 - part
        check(left > 0, "No baseline variance left")
        return sqrt(left / (self.seen - 1))


def thresholds(a, b):
    wt = a.missing / a.n
    wc = b.missing / b.n
    check(wt > 0 and wc > 0, "Expected missing assessments in both arms")
    pooled = sqrt(
        ((a.n - 1) * a.start_sd**2 + (b.n - 1) * b.start_sd**2) / (a.n + b.n - 2)
    )
    gap = a.change - b.change
    for name, margin in [
        ("3_percent", 0.03 * LIMIT),
        ("0.2_SD", 0.2 * pooled),
        ("zero", 0),
    ]:
        for case, t, c in [
            ("extra_loss_treated", 1, 0),
            ("less_loss_control", 0, -1),
            ("opposite_equal", 1, -1),
        ]:
            shift = (gap - margin) / (wt * t - wc * c)
            result = a.hypothetical(t * shift) - b.hypothetical(c * shift)
            check(isclose(result, margin, abs_tol=1e-12), "Failed to recover margin")
            yield {
                "criterion": name,
                "margin": margin,
                "assumption": case,
                "extra_loss_treated": t * shift,
                "extra_loss_control": c * shift,
                "treated_missing_change": a.change - t * shift,
                "control_missing_change": b.change - c * shift,
            }


def missing(a, b):
    for trial, dt, dc in [
        ("same", 0, 0),
        ("five_more", 5, 0),
        ("five_both", 5, 5),
        ("five_less_control", 0, -5),
        ("opposite", 5, -5),
        ("ten_more", 10, 0),
    ]:
        yield {
            "case": trial,
            "treated_extra_loss": dt,
            "control_extra_loss": dc,
            "gap": a.hypothetical(dt) - b.hypothetical(dc),
        }


def death(a, b):
    for name, t, c in [
        ("unfavorable", 0, LIMIT),
        ("same_as_observed", a.end, b.end),
        ("five_lower_treated", a.end - 5, b.end),
        ("favorable", LIMIT, 0),
    ]:
        for composite in (True, False):
            x = a.final(t, composite)
            y = b.final(c, composite)
            yield {
                "case": name,
                "measure": "composite" if composite else "survivors",
                "missing_alive_treated": t,
                "missing_alive_control": c,
                "final_treated": x,
                "final_control": y,
                "final_difference": x - y,
                "change_difference": x - y - (a.start - b.start) if composite else "",
            }


def covariance(a, b, unseen_sd):
    """Conditional ordinary least squares on a final score with one baseline covariate."""
    # Requires paired observations on the same people, and assumes baseline means among
    # completers equal the whole-arm means. Neither fact can be established from the tables.
    xx = yy = xy = 0.0
    sds = {}
    for k, g in zip(SIDES, (a, b), strict=True):
        sx = g.conditional_sd(unseen_sd)
        cross = (sx**2 + g.end_sd**2 - g.change_sd**2) / 2
        check(abs(cross) <= sx * g.end_sd, "Infeasible implied covariance")
        xx += (g.seen - 1) * sx**2
        yy += (g.seen - 1) * g.end_sd**2
        xy += (g.seen - 1) * cross
        sds["baseline_sd_" + k] = sx
    df = a.seen + b.seen - 3
    check(
        df == 101 and xx > 0 and yy * xx >= xy**2,
        "Unexpected degrees of freedom or moments",
    )
    slope = xy / xx
    xgap = a.start - b.start
    contrast = a.end - b.end - slope * xgap
    se = sqrt((yy - xy * slope) / df * (1 / a.seen + 1 / b.seen + xgap**2 / xx))
    return dict(
        missing_sd="match_observed_to_all" if unseen_sd is None else unseen_sd,
        **sds,
        slope=slope,
        contrast=contrast,
        se=se,
        df=df,
        lower=contrast - T101 * se,
        upper=contrast + T101 * se,
    )


def checks(folder):
    visits = extract.tsv(DEST / "visits.tsv")
    symptoms = extract.tsv(DEST / "symptoms.tsv")
    idx = {(r["trial"], r["endpoint"]): r for r in symptoms}
    check(len(idx) == len(symptoms) == 20, "Symptom scope")
    by_subject = {(r["trial"], r["arm"]): r for r in visits}
    check(len(by_subject) == len(visits) == 6, "Trial arms")
    reg = appraise.index(read_csv(DEST.parent / "records.csv"))
    screen = {adverse.key(r): r for r in read_csv(folder / "terms.csv")}
    for r in symptoms:
        expected = [int(by_subject[r["trial"], side]["randomized"]) for side in SIDES]
        if r["trial"] == "rgm":
            expected = [16, 13]  # participants who contributed follow-up
        check([int(r["n_" + side]) for side in SIDES] == expected, "Denominator")
        if r["registry_kind"]:
            record = screen["resveratrol", r["registry_kind"], int(r["registry_index"])]
            check(appraise.arms(record) == appraise.arms(r), "Different registry term")
        elif r["trial"] == "us" and r["endpoint"] in ["serious", "left_study"]:
            target = "serious" if r["endpoint"] == "serious" else "incomplete"
            check(
                appraise.arms(r) == appraise.arms(reg["resveratrol", target]),
                "Trial totals",
            )
    records = []
    for side in SIDES:
        r = by_subject["us", side]
        m = reg["resveratrol", "adl"]
        arm = Arm(
            int(r["randomized"]),
            int(r["observed"]),
            *[
                float(r[k])
                for k in ("start", "start_sd", "end", "end_sd", "change", "change_sd")
            ],
            int(idx["us", "death"][side]),
        )
        check(arm.missing == int(idx["us", "left_study"][side]), "Flow")
        check(
            arm.seen == int(m["n_" + side])
            and -arm.change == float(m[side])
            and arm.change_sd == float(m[side + "_spread"]),
            "Registry loss magnitudes",
        )
        records.append(arm)
    return records, idx


def digestive(index):
    for side in SIDES:
        gi, d, n = [
            int(index["us", term][side]) for term in ("gi", "diarrhea", "nausea")
        ]
        check(max(d, n) <= gi, "Counts outside umbrella category")
        yield {
            "arm": side,
            "gi": gi,
            "diarrhea": d,
            "nausea": n,
            "gi_without_diarrhea": gi - d,
            "either_min": max(d, n),
            "either_max": min(gi, d + n),
            "both_min": max(0, d + n - gi),
            "both_max": min(d, n),
            "neither_in_gi_min": max(0, gi - d - n),
            "neither_in_gi_max": gi - max(d, n),
        }


def event_check():
    rgm = extract.tsv(DEST / "rgm_events.tsv")
    check([int(r["row"]) for r in rgm] == list(range(1, 11)), "Incomplete Table 4")
    for side, number in zip(SIDES, (7, 29), strict=True):
        vals = [int(r[side]) for r in rgm]
        yield {
            "arm": side,
            "text_events": number,
            "largest_table_row": max(vals),
            "sum_table_rows": sum(vals),
            "largest_exceeds_text": int(max(vals) > number),
        }


def exposure():
    row = next(
        r
        for r in read_csv(HERE.parent / "current_v17/resveratrol/exposure.csv")
        if r["form"] == "parent"
    )
    check(
        float(row["csf_ng_ml"]) == 0.45 and float(row["csf_se"]) == 0.14,
        "Unexpected exposure",
    )
    scale = 1000 / float(row["weight"])
    nm = scale * float(row["csf_ng_ml"])
    check(isclose(nm, float(row["csf_nm"])), "Conversion")
    return {
        "molecular_weight": float(row["weight"]),
        "csf_ng_ml": float(row["csf_ng_ml"]),
        "se_ng_ml": float(row["csf_se"]),
        "csf_nm": nm,
        "se_nm": scale * float(row["csf_se"]),
        "neuron_nominal_nm": 12500,
        "ratio": 12500 / nm,
    }


def run(folder):
    (a, b), idx = checks(folder)
    outputs = {
        "tipping": thresholds(a, b),
        "absent": missing(a, b),
        "death": death(a, b),
        "conditional": (covariance(a, b, sd) for sd in (None, 0, 15, 25)),
        "symptom_counts": (
            {**r, **counts.risk(*appraise.arms(r))} for r in idx.values()
        ),
        "digestive": digestive(idx),
        "episodes": event_check(),
        "exposure": [exposure()],
    }
    for name, rows in outputs.items():
        save_csv(folder / (name + ".csv"), [adverse.report(r) for r in rows])
    print(
        "Three formulations, US missing-score and conditional covariance checks, symptom counts, exposure"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=DEST)
    run(p.parse_args().tables)
