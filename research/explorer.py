"""Publish the complete listed-drug panel with the same rows offline and online."""

import csv
import io
import math
from collections import Counter
from html import escape

import decision
import figures
import simulation_page
from charts import read
from treatment.other_trials import publish
from treatment.outside_growth import paired_chart
from treatment.what_changes import change_chart
from treatment.other_times import time_chart
from treatment.equal_repeats import cost_chart
from treatment.active_parent import fit_chart
from treatment.paired_trials import display as more_trials
from treatment.original_screens import display as screens
from treatment.cell_functions import display as cell_growth
from treatment.lower_dose import display as dose
from treatment.target_check import display as protein
from treatment.human_observations import display as exposure
from treatment.hidden_measures import display as hidden
from treatment.active_forms import display as forms
from treatment.repeat_value import display as again
from treatment.cell_readouts import display as marker
from treatment.tracked_times import display as clock
from treatment.nilotinib import display as nilotinib
from treatment.other_routes import display as other_routes
from treatment.plate_references import display as plate_references
from treatment.close_calls import display as close_calls
from treatment.blood_bands import display as blood_bands
from treatment.active_comparisons import display as active_comparisons
from treatment.missing_reports import display as missing_reports
from treatment.follow_up_groups import display as follow_up_groups
from treatment.matched_cells import display as matched_cells
from treatment.paired_levels import display as paired_levels
from treatment.tissue_check import display as tissue_check
from treatment.drug_readouts import display as drug_readouts
from treatment.wider_tests import display as wider_tests
from treatment.shared_placebo import display as shared_placebo
from treatment.trial_events import display as trial_events
from treatment.split_studies import display as split_studies
from treatment.new_screens import display as new_screens
from treatment.solvent_repeats import display as solvent_repeats
from treatment.repeat_pattern import display as repeat_pattern
from treatment.free_drug import display as free_drug
from treatment.borrow_cells import display as borrow_cells
from treatment.image_counts import display as image_counts
from treatment.specificity import display as three_patterns
from treatment.matched_trials import display as matched_trials
from treatment.reported_peaks import display as peaks
from treatment.survey_exams import publish as exams
from treatment.daily_function import publish as follow
from treatment.cell_checks import publish as cell_tests

GROWTH = {"clear": "At least 80%", "warning": "Below 80%", "unknown": "No data"}
ROLES = {"pass": "Yes", "fail": "No", "unknown": "No data"}
RANKS = {
    "pg_rank": "ParticleGAN",
    "repeat_rank": "ParticleGAN repeat",
    "neighbors_rank": "Chemical neighbors",
    "pc3_rank": "One other cell type (PC3)",
    "joint_rank": "Two other cell types",
    "state_rank": "CellGemma · measured profile",
    "generated_rank": "CellGemma · generated profile",
    "mean_rank": "Average weights",
    "assay_rank": "Our assay networks",
    "other_rank": "Raw response in other cells",
    "fingerprint_rank": "Chemical structure",
    "simple_rank": "Regression without ParticleGAN",
}
METHOD = {
    "pg_rank": "ParticleGAN",
    "repeat_rank": "ParticleGAN repeat",
    "neighbors_rank": "Three neighbors",
    "pc3_rank": "PC3 transfer",
    "joint_rank": "Joint transfer",
    "state_rank": "CellGemma measured",
    "generated_rank": "CellGemma generated",
    "mean_rank": "Example mean",
    "assay_rank": "Assay networks",
    "other_rank": "Other cells",
    "fingerprint_rank": "Fingerprint",
    "simple_rank": "Regression without ParticleGAN",
}
MEASURES = {
    "target_call": "Gene change",
    "lower_call": "Lower level",
    "early_call": "Earlier",
}


def listed():
    rows = sorted(
        (r for r in read("repurpose/assays.csv") if r["role"] == "listed"),
        key=lambda a: int(a["pg_rank"]),
    )
    scores = [r for r in read("repurpose/rankings.csv") if r["role"] == "listed"]
    by_key = {r["key"]: r for r in rows}
    if len(scores) != len(by_key) or {r["key"] for r in scores} != by_key.keys():
        raise ValueError("Ranked medicines differ from the listed panel")
    for field in RANKS:
        method = METHOD[field]
        if any(not math.isfinite(float(r[method])) for r in scores):
            raise ValueError(f"Missing score for {method}")
        ordered = sorted(scores, key=lambda r: (-float(r[method]), r["key"]))
        for rank, score in enumerate(ordered, start=1):
            row = by_key[score["key"]]
            if row.setdefault(field, str(rank)) != str(rank):
                raise ValueError(f"Inconsistent rank for {method}")
    if len({r["key"] for r in rows}) != len(rows) or any(
        not r["listing"] for r in rows
    ):
        raise ValueError("Nonunique or missing product")
    return decision.updates(rows)


def expanded(original):
    """Add directly measured medicines without inventing model features or ranks."""
    reference = {r["key"]: r for r in original}
    rows = read("extended/enrolled.csv")
    by_key = {r["key"]: r for r in rows}
    results = read("extended/results.csv")
    if (
        len(rows) != len(by_key)
        or len(rows) != len(results)
        or set(by_key) != {r["key"] for r in results}
        or {r["key"] for r in rows if r["group"] == "original"} != set(reference)
    ):
        raise ValueError("Missing or duplicated comparison")
    added = []
    for r in results:
        q = by_key[r["key"]]
        if any(q[k] != r[k] for k in ("key", "group", "name", "listing")):
            raise ValueError("Inconsistent medicine")
        if r["group"] == "original":
            o = reference[r["key"]]
            if (
                o["exposure"] != r["result_1"]
                or o["name"] != r["name"]
                or (o["second_result"] and o["second_result"] != r["result_2"])
            ):
                raise ValueError("Original comparison changed")
            continue
        if r["group"] != "added":
            if r["listing"] or r["group"] not in {"history", "other"}:
                raise ValueError("Review product record")
            continue
        if not q["listing"] or q["has_10"] != "False":
            raise ValueError("Review added medicine")
        result = r["result_1"] if q["peak_1"] else r["result_2"]
        if r["result"] != result or result not in {
            "no peak",
            "no level",
            "one level",
            "RNA miss",
        }:
            raise ValueError("Review additional results before publishing")
        added.append(
            dict(
                r,
                added=True,
                exposure=r["result_1"],
                second_peak=q["peak_2"],
                second_result=r["result_2"] if q["peak_2"] else "",
                references=[],
                target_call="unknown",
                growth_10="unknown",
                two_doses="unknown",
                pair="fail" if result == "RNA miss" else "unknown",
            )
        )
    return [*original, *added]


def export(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    keys = [
        "key",
        "name",
        "listing",
        *RANKS,
        "threshold",
        "target",
        "target_call",
        "lower",
        "lower_call",
        "early",
        "early_call",
        "unbound",
        "high_pert_dose",
        "high_score",
        "low_pert_dose",
        "low_score",
        "pair",
        "pair_growth",
        "exposure",
        "growth_10",
        "panel_10",
        "a549_10",
    ]
    writer.writerow(keys)
    for r in rows:
        writer.writerow([r[k] for k in keys])
    return out.getvalue()


def evidence():
    studies = {r["key"]: r for r in read("direct_trials/medicines.csv")}
    notes = {r["key"]: r["summary"] for r in read("clinical_overlap/notes.csv")}
    notes.update({r["key"]: r["summary"] for r in read("direct_trials/notes.csv")})
    changes = {
        r["key"]: r
        for r in read("clinical_overlap/alternatives.csv")
        if r["pair_at"] in ("first", "second")
    }
    return studies, notes, changes


TRIALS, NOTES, CHANGES = evidence()
WIDER = {r["key"]: r for r in read("other_trials/medicines.csv")}
ADDITIONAL = {k for k, r in WIDER.items() if int(r["additional"])}
ALL_COMPARISONS = hidden.DIRECT | ADDITIONAL | more_trials.NEW | {k for k, r in WIDER.items() if int(r["prior"])}
GAP_COMPARISONS = {k for k in ALL_COMPARISONS if more_trials.MEDS[k]["lab"] == "Too little data"}
FIRST_GAP = {k for k in GAP_COMPARISONS if not int(WIDER[k]["prior"])}
SERIOUS_TERMS = {k for k, r in WIDER.items() if int(r["reported_terms"])}
NEURAL = {
    "CHEMBL1431": "In a separate brain cell study, readings labelled metformin went in opposite directions at our two chosen levels.",
    "CHEMBL477772": "A second lab saw a change in the desired direction, but even its lowest test exceeded a revised blood estimate.",
}


def study_note(key, name):
    trial = TRIALS.get(key, {})
    count = int(trial.get("records", 0))
    other = CHANGES.get(key)
    info = NOTES.get(key)
    links = []
    if info:
        links.append(escape(info))
    if other:
        links.append(
            "A second blood estimate puts one or both tests out of range."
            if other["pair_at"] == "first"
            else "A second blood estimate allows a comparison. The gene change falls short."
        )
    if count:
        usable = int(trial["with_comparison"])
        if usable:
            label = f"Comparable groups in {usable} of {count} " + (
                "trial" if count == 1 else "trials"
            )
        else:
            label = (
                "Why we set this study aside"
                if count == 1
                else f"Why we set {count} studies aside"
            )
        links.append(
            f'<a href="https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/direct_trials/GUIDE.md#{key.lower()}" aria-label="{label} for {name}">{label}</a>'
        )
    if other or (info and not count):
        links.append(
            f'<a href="https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/clinical_overlap/LINKS.md#{key.lower()}" aria-label="Review the evidence for {name}">Review the evidence</a>'
        )
    return f'<span class="human-note">{" ".join(links)}</span>' if links else ""


COMPARABLE = {k for k, r in TRIALS.items() if int(r["with_comparison"])}
OPEN_COMPARABLE = {k for k in COMPARABLE if TRIALS[k]["lab"] == "Too little data"}
FORMS = {r["key"]: r for r in read("available_peaks/adjustments.csv")}
HELD = {k for k, r in FORMS.items() if r["review"]}
PLASMA = {r["key"]: r for r in read("plasma_review/updates.csv")}
SOURCE_CHECK = {
    r["key"]: r["result_in_groups"]
    for r in read("source_check/summary.csv")
    if int(r["flagged"])
}
SOURCE_MESSAGES = {
    "pair across studies": "Two lab readings fit in every group we checked.",
    "depends on study or binding": "Whether two readings fit depends on the study or the amount of free drug.",
    "no pair in checked studies": "The blood levels we checked were too low for two readings. The earlier result uses a higher estimate.",
}
PARENT = {r["key"]: r for r in read("parent_levels/updates.csv")}
ALTERNATIVES = {r["key"] for r in read("parent_levels/alternatives.csv") if r["some_pair"] == "1"}
ADDED_BLOOD = set(PARENT) | set(PLASMA) | {r["key"] for r in read("exposure_gaps/updates.csv")}
QUALITY = {r["key"]: r for r in read("exposure_gaps/quality.csv")}
REPEATED = {
    k
    for k, r in QUALITY.items()
    if k not in HELD and r["repeat_check"] == "Same levels" and r["original"] == "Fell short"
}
OTHER_LEVELS = {
    k for k, r in QUALITY.items() if r["repeat_check"] == "Other levels fell short"
}
RECHECK = {r["key"] for r in read("parent_levels/repeat_status.csv") if r["repeat_check"] == "Needs more readings"}
NEARBY = {k for k, r in QUALITY.items() if r["well_near_request"] == "1"}


WELLS = {r["key"]: r for r in read("individual_wells/review.csv")}
RECOVERED = {
    key for key, row in WELLS.items()
    if key not in HELD and row["original"] == "Too little data" and int(row["added"] or 0)
}
WITH_PAIR = {key for key in RECOVERED if WELLS[key]["paired"] == "1"}
WELL_NOTES = {
    "CHEMBL741": "The plates disagreed at both levels. The average fell short at each one.",
    "CHEMBL408513": "The individual plates disagreed. This needs another check before drawing a conclusion."
}


FLAGS = {r["key"]: r for r in read("flagged_samples/impact.csv") if r["study"] == "alz"}
FLAGGED = {k for k,r in FLAGS.items() if int(r["flagged_levels"]) > 0}
FLAGGED_PAIRS = {k for k,r in FLAGS.items() if int(r["all_pair"]) > int(r["usable_pair"])}
if (len(FLAGS), len(FLAGGED), len(FLAGGED_PAIRS)) != (183, 0, 0):
    raise ValueError("Review the flagged samples")
FLAGGED -= HELD
FLAGGED_PAIRS -= HELD


def flag_note(key):
    if key == "CHEMBL580":
        note = "The one flagged reading in this test was far above the estimated blood level."
    elif key in FLAGGED_PAIRS:
        note = "A second level would require a rejected sample. The pair would still miss the target."
    elif key in FLAGGED:
        note = "None of the samples flagged for variable counts met the target."
    else:
        return ""
    return f'<span class="human-note">{escape(note)} <a href="#flags">Rejected samples</a></span>'


def individual_note(key):
    note = WELL_NOTES.get(key, "")
    if key in RECOVERED:
        n = int(WELLS[key]["added"])
        extra = "one extra reading" if n == 1 else f"{n} extra readings"
        pair = "We can now compare two levels, but need repeats." if key in WITH_PAIR else "We still lack a second level."
        note = f"We recovered {extra}. {pair} {note}".strip()
    if not note:
        return ""
    return f'<span class="human-note">{escape(note)} <a href="#individual">Individual samples</a></span>'


def plate_note(key):
    if key in PARENT:
        return ""
    r = QUALITY[key]
    if key in PLASMA:
        if PLASMA[key]["priority"] == "one reading throughout range":
            return "The one reading in range came from two plates."
        return ""
    if key in REPEATED:
        return "Two or more plates had a usable sample at each level."
    if key in OTHER_LEVELS:
        return "We checked again using other levels with repeats on two plates. This also fell short."
    if key in RECHECK:
        if r["fixed_repeated_miss"] == "1":
            return "One level had a repeat and missed the target. The other level needs a repeat."
        return "We couldn’t check this result again with two plates at each level."
    if r["original"] == "Depends on the study":
        return "Two samples out of three passed quality checks at each of the two promising levels."
    if r["single_level"]:
        if r["single_passing_plates"] == "1":
            return "Only one plate had a passing sample for that reading. It needs a repeat."
        return "At least two plates had a passing sample for the existing reading."
    if key in NEARBY:
        return "We found a single passing sample near a proposed level. It can’t replace the missing test."
    if r["one_plate_each"] == "1":
        return "Two levels had some usable samples, but there weren’t repeats at both. The gene result is still missing."
    return ""


PARTIAL = {r["key"]: r for r in read("parent_levels/single_status.csv")}
STAGES = {r["key"]: r for r in read("exposure_gaps/stages.csv")}
FIXED = {k for k, r in PARTIAL.items() if k not in HELD and r["current"] == "fixed miss"}
MATCHED = {k for k, r in STAGES.items() if int(r["early_lists"]) > 0}


GROWTH_CHECKS = {r["key"]: r for r in read("growth_panels/coverage.csv")}
EXTRA_TESTS = {k for k, r in GROWTH_CHECKS.items() if r["new_panel"]}
CONFLICTS = {k for k, r in GROWTH_CHECKS.items() if r["warnings_near_plan"]}
COVERED = {
    k for k, r in GROWTH_CHECKS.items()
    if r["current_plan"] == "both levels covered" and k not in CONFLICTS
}


SANGER = {r["key"]: r for r in read("growth_transfer/followups.csv")}
MORE_SANGER = {r["key"] for r in read("growth_transfer/additional_checks.csv") if r["eligible"] == "1"}


def lab_note(key):
    r = SANGER.get(key)
    if key in MORE_SANGER:
        msg = "Sanger measured two more levels to consider for a gene test."
    elif r and "warning" in (r["solvent"], r["untreated"]):
        msg = "Another lab saw a growth warning."
    elif r and r["solvent"] == "both levels":
        msg = "Sanger also measured growth near both levels without a warning."
    elif r and r["solvent"] == "partial":
        msg = "Sanger could only check part of this plan."
    else:
        return ""
    return f'<span class="human-note">{escape(msg)} <a href="#growth-model">Sanger results</a></span>'


def external_note(key):
    r = GROWTH_CHECKS[key]
    if key in SANGER and SANGER[key]["solvent"] == "both levels" and key not in EXTRA_TESTS:
        return lab_note(key)
    if key in CONFLICTS:
        msg = "Put this plan on hold. Another growth test fell below 80% near a proposed level."
    elif key in EXTRA_TESTS:
        msg = "Other growth tests give us two levels to check for gene changes."
        if r["also_covered_by"]:
            msg += " Two screens cover both levels."
        if int(r["intervening_misses"]):
            msg += " An existing gene reading between those levels fell short."
    elif key in COVERED:
        msg = "Another screen also has growth data near both levels without a warning."
    elif r["current_plan"]:
        msg = "We couldn’t confirm growth at both levels in another screen."
    elif r["other_study_or_parent_review"]:
        msg = ("The oral drug itself was undetectable in blood. A breakdown product needs a separate check."
               if "parent" in r["other_study_or_parent_review"] else
               "The two proposed levels don’t work with both blood studies.")
    elif r["lab"] == "Depends on the study":
        msg = "Two growth tests also raised warnings at the higher level. We’d set this aside."
    else:
        return lab_note(key)
    return f'<span class="human-note">{escape(msg)} <a href="#growth-data">Growth checks</a></span>' + lab_note(key)


LEVEL_GAPS = {r["key"]: r for r in read("parent_levels/gaps.csv")}
NEW_PAIRS = {r["key"]: r for r in read("missing_levels/comparisons.csv")}
LOWER_PAIRS = {k for k, r in NEW_PAIRS.items() if r["changed"] == "1"}


def measurement_note(key):
    extra = []
    if key in NEW_PAIRS:
        if NEW_PAIRS[key]["nearby_warning_at_old_pair"] == "1":
            extra.append("The earlier, higher pair had a growth warning nearby.")
    elif key in LEVEL_GAPS and LEVEL_GAPS[key]["question"] == "top reading fixed":
        extra.append("The high reading is already at the top of the lab range.")
    elif LEVEL_GAPS.get(key, {}).get("name") == "ganaxolone" and LEVEL_GAPS[key]["question"] == "different pairs by estimate":
        extra.append("The two blood estimates require different pairs of readings.")
    if key in FIXED:
        extra.append(
            "The higher reading missed the gene target. A lower reading alone cannot change that."
        )
        if PARTIAL[key]["both_estimates"] == "different coverage":
            extra.append("Another blood estimate changes which readings count.")
    if key in STAGES and key not in NEW_PAIRS:
        t = STAGES[key]
        if t["needed"] == "2":
            extra.append(
                "A new pair would change both levels."
                if key in FIXED
                else "Growth data cover two proposed lab levels."
            )
            if t["sensitivity"] == "pair changes":
                extra.append("The pair does not work with both blood estimates.")
            elif t["sensitivity"] == "use lower levels":
                extra.append("Another blood estimate calls for lower levels.")
    if key in MATCHED:
        extra.append("At least one model picked this medicine in its first ten.")
    note = plate_note(key)
    if note:
        extra.append(note)
    return f'<span class="human-note">{" ".join(extra)}</span>' if extra else ""



DONORS = {}
for record in read("donor_check/levels.csv"):
    if record["primary"] == "True" and record["enough"] == "True":
        DONORS.setdefault(record["key"], []).append(record)


def donor_note(key):
    notes = []
    for item in sorted(DONORS.get(key, []), key=lambda row: float(row["level"])):
        level = float(item["level"])
        passed, units = int(item["above"]), int(item["units"])
        if not 0 <= passed <= units:
            raise ValueError("invalid donor count")
        note = f"At {level} µM, {passed} of {units} control lines cleared the gene target in developing nerve cells."
        if item["under_high"] == "False":
            note += " That level exceeded our blood estimates."
        elif item["under_low"] != "True":
            note += " We couldn’t place that level within the lower blood estimate."
        notes.append(note)
    if not notes:
        return ""
    return (
        f'<span class="human-note">{" ".join(notes)} '
        '<a href="#donor-check">See the separate test</a></span>'
    )


def row(r):
    ranks = "" if r.get("added") else " ".join(str(int(r[k])) for k in RANKS)
    places = escape(r["listing"].replace("|", " · "))
    name = escape(r["name"][:1].upper() + r["name"][1:])
    result, why = decision.outcome(r)
    key = r["key"]
    link = int(TRIALS.get(key, {}).get("records", 0)) > 0
    text = study_note(key, name) + measurement_note(key) + external_note(key) + individual_note(key) + flag_note(key)
    text += publish.drug_note(WIDER[key])
    text += cell_tests.note(key)
    text = cost_chart.note(key) + change_chart.note(key) + time_chart.note(key) + paired_chart.note(key) + donor_note(key) + text
    if key in SOURCE_CHECK:
        caution = SOURCE_MESSAGES[SOURCE_CHECK[key]]
        text = (
            f'<span class="human-note">{caution} '
            '<a href="#source-check">Check the blood estimates</a></span>' + text
        )
    if key in PARENT:
        text += '<span class="human-note"><a href="#parent-levels">What the blood study showed</a></span>'
    elif key in ALTERNATIVES:
        text += '<span class="human-note">Two readings fit in some study groups. The gene change fell short. <a href="#parent-levels">Why we still need data</a></span>'
    if key in PLASMA:
        text += '<span class="human-note"><a href="#blood-studies">What the new blood study tells us</a></span>'
    if key in HELD:
        text = cost_chart.note(key) + '<span class="human-note"><a href="#drug-form">Why we set the readings aside</a></span>'
    if key in RECOVERED:
        why = "The original study lacked two reliable levels within the blood estimate."
    text = ('<span class="human-note"><a href="#nilotinib">Check daily function against placebo</a></span>' if key == "CHEMBL255863" else "") + screens.note(key) + cell_growth.note(key) + dose.note(key) + exposure.note(key) + protein.note(key) + fit_chart.note(key) + text
    text = other_routes.note(key) + shared_placebo.note(key) + trial_events.note(key) + matched_trials.note(key) + three_patterns.note(key) + image_counts.note(key) + borrow_cells.note(key) + free_drug.note(key) + repeat_pattern.note(key) + solvent_repeats.note(key) + new_screens.note(key) + split_studies.note(key) + text
    reviewed = r.get("audit", {}).get("source") in {
        "clinical study",
        "adult study",
        "measured free",
        "total upper bound",
    }
    readings = (
        '<td class="early" data-label="Model test" colspan="4">Outside the original test</td>'
        if r.get("added")
        else "".join(
            f'<td data-label="{label}" class="early">{ROLES[r[k]]}</td>'
            for k, label in MEASURES.items()
        )
        + f'<td data-label="Growth" class="early">{GROWTH[r["growth_10"]]}</td>'
    )
    if key in HELD and not r.get("added"):
        readings = '<td class="early" data-label="Model test" colspan="4">Check drug form</td>'
    return (
        f'<tr id="drug-{escape(r["key"])}" data-ranks="{ranks}" '
        f'{cell_tests.attrs(key)}'
        f'data-nextpairs="{int(key in NEW_PAIRS)}" data-lowerpairs="{int(key in LOWER_PAIRS)}" '
        f'data-flagged="{int(key in FLAGGED)}" data-flagpair="{int(key in FLAGGED_PAIRS)}" '
        f'data-recovered="{int(key in RECOVERED)}" data-twoadded="{int(key in WITH_PAIR)}" '
        f'data-newtests="{int(key in EXTRA_TESTS)}" data-caution="{int(key in CONFLICTS)}" '
        f'data-backed="{int(key in COVERED)}" '
        f'data-recent="{int(key in ADDED_BLOOD)}" '
        f'data-follow="{int(r.get("can_check", False))}" '
        f'data-needed="{r.get("needs", "")}" data-gap="{decision.gap(r)}" data-reviewed="{int(reviewed)}" '
        f'data-repeated="{int(key in REPEATED)}" data-recheck="{int(key in RECHECK)}" '
        f'data-replaced="{int(key in OTHER_LEVELS)}" data-nearby="{int(key in NEARBY)}" '
        f'data-fixed="{int(key in FIXED)}" data-matched="{int(key in MATCHED)}" '
        f'data-peakgroup="{int(key in peaks.GROUP)}" data-peaknew="{int(key in peaks.NEW)}" '
        f'data-clockpair="{int(key in clock.PAIR)}" data-clocknew="{int(key in clock.NEW)}" '
        f'data-clockmissing="{int(key in clock.MISSING)}" '
        f'data-markerpair="{int(key in marker.LOCAL)}" data-markerflag="{int(key in marker.HIT)}" '
        f'data-markerwarn="{int(key in marker.WARN)}" data-markerblood="{int(key in marker.BLOOD)}" '
        f'data-againfirst="{int(key in again.FIRST)}" data-againboth="{int(key in again.AGAIN)}" '
        f'data-formmatch="{int(key in forms.RELATED)}" data-formpair="{int(key in forms.TWO)}" '
        f'data-formrepeat="{int(key in forms.REPEAT)}" data-formhold="{int(key in forms.HOLD)}" '
        f'data-hiddenall="{int(key in hidden.WIDE)}" data-hiddennew="{int(key in hidden.NEW)}" '
        f'data-hiddenitem="{int(key in hidden.ITEM)}" '
        f'data-exposurepeak="{int(key in exposure.PEAK)}" data-exposurefits="{int(key in exposure.FITS)}" '
        f'data-exposurerobust="{int(key in exposure.ROBUST)}" data-exposurefluid="{int(key in exposure.FLUID)}" '
        f'data-proteinmatch="{int(key in protein.MATCH)}" data-proteintwo="{int(key in protein.TWO)}" '
        f'data-proteinstable="{int(key in protein.STABLE)}" '
        f'data-dosechecked="{int(key in dose.CHECKED)}" data-doseover="{int(key in dose.OVER)}" '
        f'data-doserepeat="{int(key in dose.REPEAT)}" data-doseskip="{int(key in dose.SKIP)}" '
        f'data-rawextra="{int(key in cell_growth.EXTRA)}" data-rawflag="{int(key in cell_growth.FLAG)}" '
        f'data-rawnew="{int(key in cell_growth.NEW)}" '
        f'data-screenfirst="{int(key in screens.FIRST)}" data-screenknown="{int(key in screens.KNOWN)}" '
        f'data-screensignal="{int(key in screens.SIGNAL)}" data-screensalt="{int(key in screens.SALT)}" '
        f'data-humanfirst="{int(key in more_trials.FIRST)}" data-humantarget="{int(key in more_trials.DIRECT)}" '
        f'data-anytrial="{int(key in ALL_COMPARISONS)}" data-gaptrial="{int(key in GAP_COMPARISONS)}" '
        f'data-firsttrial="{int(key in FIRST_GAP)}" data-wider="{int(key in ADDITIONAL)}" '
        f'data-seriousterms="{int(key in SERIOUS_TERMS)}" '
        f'data-comparable="{int(key in COMPARABLE)}" data-open-pair="{int(key in OPEN_COMPARABLE)}" '
        f'data-retest="{int(key in change_chart.EXCLUDED)}" '
        f'data-alone="{int(key in change_chart.ONE)}" '
        f'data-fit="{fit_chart.STATUS.get(key, "")}" '
        f'data-fitstrict="{int(key in fit_chart.STRICT)}" '
        f'data-cost="{cost_chart.PART.get(key, "")}" '
        f'data-timed="{int(key in time_chart.LEVELS)}" '
        f'data-paired="{int(key in paired_chart.BEST)}" '
        f'data-donors="{int(key in DONORS)}" '
        f'data-sourcecheck="{int(key in SOURCE_CHECK)}" '
        f'data-trial="{int(link)}" data-changes="{int(key in CHANGES)}" '
        f'data-main="{r["target_call"]}" data-growth="{r["growth_10"]}" '
        f'data-dose="{r["two_doses"]}" data-peak="{r["pair"]}">'
        f'<th scope="row"><span class="ordinal" hidden></span>'
        f'<span class="drug">{name}</span> <small>{places}</small>{simulation_page.medicine_link(key)}</th>'
        f'<td data-label="Result" class="result">{result}</td>'
        f'<td data-label="Why" class="reason">{peaks.note(key)}{clock.note(key)}{marker.note(key)}{again.note(key)}{forms.note(key)}{escape(why)}{text}</td>'
        f"{readings}</tr>"
    )


def panel(rows, url):
    cell_tests.check(rows)
    choices = "".join(
        f'<option value="{i}">{label}</option>'
        for i, label in enumerate(RANKS.values())
    )
    counts = Counter(decision.outcome(r)[0] for r in rows)
    groups = "".join(
        f'<option value="{label}">{label} ({counts[label]})</option>'
        for label in [decision.PASS, decision.MIXED, decision.MISS, decision.UNKNOWN]
        if counts[label] or label == decision.PASS
    )
    reasons = {
        "material": "Check drug form",
        "lower": "All tests too high",
        "single": "One reading in range",
        "close": "Readings too close",
        "uncertain": "Uncertain range",
        "blood": "No blood estimate",
    }
    missing = Counter(decision.gap(r) for r in rows)
    gaps = "".join(
        f'<option value="{reason}">{label} ({missing[reason]})</option>'
        for reason, label in reasons.items()
        if missing[reason]
    )
    reviewed = sum(
        r.get("audit", {}).get("source")
        in {"clinical study", "adult study", "measured free", "total upper bound"}
        for r in rows
    )
    more = sum(r.get("needs") == "1" for r in rows)
    cheapest = f'<option value="one">One more level ({more})</option>' if more else ""
    if set(STAGES) != {r["key"] for r in rows if r.get("can_check", False)} or set(
        PARTIAL
    ) - HELD != {r["key"] for r in rows if decision.gap(r) in {"single", "close"}}:
        raise ValueError("Stale measurement plan")
    if (
        set(WELLS) != set(QUALITY) or not set(WELL_NOTES) <= set(WELLS)
        or any(WELLS[k]["original"] != QUALITY[k]["original"] for k in WELLS)
        or (len(RECOVERED), len(WITH_PAIR)) != (0, 0)
    ):
        raise ValueError("Stale individual readings")
    if len(QUALITY) != len(rows) or any(
        QUALITY[r["key"]]["original"] != r["before_material"]
        or QUALITY[r["key"]]["name"] != r["name"]
        for r in rows
    ):
        raise ValueError("Outdated plate check")
    if (
        LEVEL_GAPS.keys() != {r["key"] for r in rows if decision.outcome(r)[0] == "Too little data"}
        or not NEW_PAIRS.keys() <= paired_chart.ALL.keys()
        or (len(NEW_PAIRS), len(LOWER_PAIRS)) != (25, 7)
        or (NEW_PAIRS.keys() - LEVEL_GAPS.keys())
        or {k for k, r in LEVEL_GAPS.items() if r["higher_miss"] == "1"} != FIXED
        or any(LEVEL_GAPS[k]["name"] != plan["name"] or plan["missing_gene_readings"] != "2"
               for k, plan in NEW_PAIRS.items())
    ):
        raise ValueError("Stale concentration plans")
    quality_filters = "".join(
        f'<option value="{code}">{text} ({len(ids)})</option>'
        for code, text, ids in [
            ("flagged", "Had rejected samples in range", FLAGGED),
            ("flagpair", "Pair only with a rejected sample", FLAGGED_PAIRS),
            ("recovered", "Recovered individual readings", RECOVERED),
            ("twoadded", "Two levels to recheck", WITH_PAIR),
            ("repeated", "Fell short with repeat samples", REPEATED),
            ("replaced", "Rechecked at other levels", OTHER_LEVELS),
            ("recheck", "Needs repeat samples", RECHECK),
            ("nearby", "One sample near a planned test", NEARBY),
        ]
        if ids
    )
    added = sum(bool(r.get("added")) for r in rows)
    if any(
        k not in QUALITY
        or QUALITY[k]["original"] != v["lab"]
        or QUALITY[k]["name"] != v["name"]
        for k, v in TRIALS.items()
    ):
        raise ValueError("Outdated study links")
    trials = len(TRIALS)
    changes = len(CHANGES)
    if (len(rows) != len(GROWTH_CHECKS)
            or any(v["name"] != GROWTH_CHECKS[v["key"]]["name"]
                   or v["before_material"] != GROWTH_CHECKS[v["key"]]["lab"] for v in rows)):
        raise ValueError("Stale growth checks")
    ordered = sorted(rows, key=lambda r: r["name"].casefold())
    return f"""
<section id="medicines" class="wrap medicines" aria-labelledby="browse-title">
  <h2 id="browse-title">Look up a medicine</h2>
  <p><a href="simulation.html#explore">Explore the {len(simulation_page.lookup())} medicines in our simulation</a> or <a href="#panel">look up all {len(rows)} medicines</a>. The table links each eligible drug to its simulation. The older lab results and trial links below use different tests.</p>
{matched_trials.section(url).lstrip(chr(10))}
{trial_events.section(url).lstrip(chr(10))}
{shared_placebo.section(url).lstrip(chr(10))}
{other_routes.section(url).lstrip(chr(10))}
{plate_references.section(url).lstrip(chr(10))}
{close_calls.section(url).lstrip(chr(10))}
{blood_bands.section(url).lstrip(chr(10))}
{active_comparisons.section(url).lstrip(chr(10))}
{missing_reports.section(url).lstrip(chr(10))}
{follow_up_groups.section(url).lstrip(chr(10))}
{tissue_check.section(url).lstrip(chr(10))}
{wider_tests.section(url).lstrip(chr(10))}
{drug_readouts.section(url).lstrip(chr(10))}
{paired_levels.section(url).lstrip(chr(10))}
{matched_cells.section(url).lstrip(chr(10))}
{split_studies.section(url).lstrip(chr(10))}
{new_screens.section(url).lstrip(chr(10))}
{solvent_repeats.section(url).lstrip(chr(10))}
{repeat_pattern.section(url).lstrip(chr(10))}
{free_drug.section(url).lstrip(chr(10))}
{borrow_cells.section(url).lstrip(chr(10))}
{image_counts.section(url).lstrip(chr(10))}
{three_patterns.section(url).lstrip(chr(10))}
{nilotinib.section(url).lstrip(chr(10))}
{screens.section(url).lstrip(chr(10))}
{cell_growth.section(url).lstrip(chr(10))}
{dose.section(url).lstrip(chr(10))}
{peaks.section(url).lstrip(chr(10))}
{clock.section(url).lstrip(chr(10))}
{marker.section(url).lstrip(chr(10))}
{again.section(url).lstrip(chr(10))}
{forms.section(url).lstrip(chr(10))}
{exposure.section(url).lstrip(chr(10))}
{protein.section(url).lstrip(chr(10))}
{hidden.section(url).lstrip(chr(10))}
{more_trials.section(url).lstrip(chr(10))}
{follow.section()}
{exams.section()}
{cell_tests.section(url).lstrip(chr(10))}
{fit_chart.section(url).lstrip(chr(10))}
{change_chart.section(url).lstrip(chr(10))}
{cost_chart.section(url).lstrip(chr(10))}
{time_chart.section(url).lstrip(chr(10))}
{paired_chart.section(url).lstrip(chr(10))}
  <details id="needed">
    <summary>Which missing measurements could change the answer?</summary>
    <p><strong>Our first search found growth data for {len(NEW_PAIRS)} possible experiments.</strong> Each still needs two gene readings. We checked them again against new blood studies and a second lab. <a href="#paired-checks">See which proposals held up</a></p>
    <p>For seven medicines the higher reading missed, so adding a lower one cannot make the pair pass. Imatinib, temozolomide and thalidomide each have two growth tests at a usable pair of levels. Neither test measured memory.</p>
    <p><a href="#next-pairs">See the {len(NEW_PAIRS)} medicines</a> · <a href="{url}/blob/main/research/treatment/missing_levels/README.md">How we checked the gaps</a> · <a href="next-pairs.csv" download>Lab levels (CSV)</a> · <a href="gaps.csv" download>All {len(LEVEL_GAPS)} gaps (CSV)</a></p>
  </details>
  <span id="other-lab"></span>
  <details id="donor-check">
    <summary>Did the Alzheimer’s signals hold up in other nerve cells?</summary>
    <p><strong>Neither trazodone nor vorinostat showed a consistent change across the nerve cells we checked.</strong> Of the 21 medicines we could check, none cleared the gene target in every control line. Trazodone missed in all 12. Vorinostat cleared it twice. In a second experiment at the same level, only one of eight paired cultures moved in the intended direction.</p>
    <figure style="max-width:34rem;margin:1rem 0">
      <img src="donors.svg" alt="Trazodone passed in zero of 12 early cell lines, vorinostat in two of 12. Vorinostat passed in zero of eight paired neuron cultures from two lines.">
      <figcaption>Early cells were nerve cell precursors from control donors. Each neuron pair compares treated cells with untreated cells from the same line and batch. The experiments differed in duration. Neither measured memory.</figcaption>
    </figure>
    <p>Some lines came from people with schizophrenia. The neuron experiment used two source lines. Neither study included an Alzheimer’s group.</p>
    <p>These separate measurements cover 20 medicines that lacked data in the first search. We still need two readings under the original conditions.</p>
    <p>On 18 medicines, the first ParticleGAN ranking tracked the new scores slightly better than regression. A second fit did worse. No drug cleared the target in all control lines. No model supplied a missing lab reading.</p>
    <p><a href="#other-lab">See all {len(DONORS)} medicines</a> · <a href="{url}/blob/main/research/treatment/donor_check/README.md">Donor results and methods</a> · <a href="donors.csv" download>Measurements by level (CSV)</a> · <a href="donor-models.csv" download>Model comparison (CSV)</a></p>
  </details>
  <details id="source-check">
    <summary>Would a different blood study change the answer?</summary>
    <p><strong>For 139 medicines, we found just one level in the main gene data.</strong> A better blood estimate alone can’t give us a second reading. For 38 others, we would need more than twice the earlier lower blood estimate to compare the readings we have.</p>
    <p>Azacitidine was the only completed comparison we flagged. We checked eight study summaries. Two readings fit in all eight and the gene changes fell short every time.</p>
    <p>At half the earlier estimate for free drug in blood, we would still have two readings for 10 of 10 medicines. At one tenth, we would have 5. These are hypothetical comparisons. We found no new lead.</p>
    <p><a href="{url}/blob/main/research/treatment/source_check/README.md">Which readings count and why</a> · <a href="pair-limits.csv" download>Limits by medicine (CSV)</a> · <a href="checked-groups.csv" download>Study results (CSV)</a></p>
  </details>
  <details id="parent-levels">
    <summary>Did more blood studies help us compare medicines?</summary>
    <p><strong>We could check vandetanib in some studies. It fell short.</strong> Other studies found too little drug in blood to compare two lab readings. We kept it in the incomplete count.</p>
    <p>We also found blood levels for four medicines. For danazol, dicyclomine and procarbazine, all the lab tests used more drug than those studies measured in blood. Metaxalone had only one test.</p>
    <p>ParticleGAN flagged tivozanib only when we ignored how much drug binds to blood proteins. The lowest usable pair would require about half the drug to be free. The reported share is under 1%.</p>
    <p><a href="{url}/blob/main/research/treatment/parent_levels/README.md">Which medicines and why</a> · <a href="parent-blood.csv" download>Blood levels (CSV)</a> · <a href="other-peaks.csv" download>Other study groups (CSV)</a></p>
  </details>
  <details id="blood-studies">
    <summary>What did the earlier blood studies show?</summary>
    <p>We found how much alitretinoin reached the blood. Even the total measured after oral use was below the only gene test we have. We need two tests at lower levels and a more precise estimate of how much drug was free.</p>
    <p>Two sources covered the same 46 medicines. Only vandetanib gained a comparison with the second source. Both its gene readings needed to meet the target. They didn’t.</p>
    <p><a href="{url}/blob/main/research/treatment/plasma_review/README.md">See the studies and limits</a> · <a href="blood-studies.csv" download>Peak levels (CSV)</a> · <a href="blood-sources.csv" download>Compare the two sources (CSV)</a></p>
  </details>
  <details id="drug-form">
    <summary>Did the lab test the same drug?</summary>
    <p>Ranitidine and nizatidine still need data. We couldn’t verify the same drug form across the lab and blood records.</p>
    <p>Across all three projects, matching records by name alone would have added seven apparent comparisons, all for COPD. We couldn’t verify the drug form for any of the seven.</p>
    <p><a href="{url}/blob/main/research/treatment/available_peaks/README.md">Check drug identities</a> · <a href="material.csv" download>Before and after (CSV)</a></p>
  </details>
  <details id="individual">
    <summary>Did we recover any missing results?</summary>
    <div class="data-plan">
      <div>
        <p><strong>No. We searched the original samples for all 183 open comparisons. None had the two levels we needed.</strong> </p>
        <p>For seven medicines we had one usable level. No new reading filled the gap, even when a usable sample could count from an otherwise rejected group. These cells are neural precursors. They cannot tell us whether memory will improve.</p>
      </div>
      <img src="plates.svg" width="540" height="249" alt="Of the first readings above the gene target, 8 of 19 repeated for lung, 23 of 36 for bone and 3 of 24 for brain.">
    </div>
    <p><strong>Can we trust one reading?</strong> We checked every drug level with usable samples on at least two lab plates, including levels above the estimated blood range. We chose one plate by its ID. When it met the gene target, we asked if the average on the remaining plates did too. Each bar counts drug levels, so one medicine can appear several times.</p>
    <p>73 of 1,286 solvent wells crossed the threshold. The chart measures agreement in the lab. It cannot tell us whether a medicine helps people.</p>
    <details><summary>See the numbers</summary><div class="table-scroll">{figures.plates().table()}</div></details>
    <p><a href="{url}/blob/main/research/treatment/individual_wells/README.md">Which results changed?</a> · <a href="{url}/blob/main/research/treatment/individual_wells/overview.csv">Chart data</a> · <a href="individual.csv" download>By medicine after identity checks (CSV)</a> · <a href="individual-levels.csv" download>By level (CSV)</a> · <a href="#flags">What about rejected samples?</a></p>
  </details>
  <details id="flags">
    <summary>Could we use samples the lab rejected?</summary>
    <p><strong>No flagged brain cell sample filled a missing comparison. We found just one usable match to check this kind of measurement error.</strong> We checked samples the lab rejected only because counts varied too much. We kept these samples out of the main results.</p>
    <p>The only match was lorazepam, tested far above the estimated free level in blood. We could not evaluate a prediction rule for brain cells. New measurements at lower concentrations are the priority.</p>
    <p>We used the readings from rejected samples to predict what usable plates would show. For drug levels within the estimated blood range, that gave 46% more error in the lung search and 56% more in the bone search than using an average. Combining 16 estimates cut the error by 2% for lung and raised it by 7% for bone compared with that same average. Neither difference was clear enough to guide the next test.</p>
    <p><a href="{url}/blob/main/research/treatment/flagged_samples/README.md">What ParticleGAN and CellGemma added</a> · <a href="flags.csv" download>Original search (CSV)</a> · <a href="flag-checks.csv" download>Prediction results (CSV)</a></p>
  </details>
  <details id="growth-data">
    <summary>Which lab tests could we do next?</summary>
    <p><strong>We found two levels to test for {len(EXTRA_TESTS)} more medicines.</strong> We matched the chemical structure in three other studies of cancer cells. They measured cell growth for 65 of the 193 medicines. We still need the gene results.</p>
    <p>We checked 34 earlier plans, including an older run of the original study. <strong>We’d put {len(CONFLICTS)} on hold.</strong> For everolimus, mitoxantrone, mycophenolate mofetil and sunitinib, at least one test fell below 80% of the untreated signal near a planned level.</p>
    <p>Of the 30 plans left, only 6 had support at both levels from another screen. For the other 24, one or both levels were missing elsewhere. Six earlier plans have results from another screen at both levels. None of those growth tests measured how brain cells function or how much drug reached the brain.</p>
    <p>Use <strong>New pairs to test</strong> or <strong>Growth warnings on earlier plans</strong> below. The lab levels are for research only.</p>
    <p><a href="#growth-model">See what a fourth study found at Sanger</a></p>
    <p><a href="{url}/blob/main/research/treatment/growth_panels/README.md">How we compared studies</a> · <a href="growth.csv" download>Original growth screen (CSV)</a> · <a href="new-tests.csv" download>New pairs (CSV)</a></p>
  </details>
  <details id="growth-model">
    <summary>Can we spot a misleading growth test?</summary>
    <div class="data-plan">
      <div>
        <p><strong>Look at growth across several drug levels.</strong> A simple model and ParticleGAN each found six warnings in ten checks. A single reading found two.</p>
        <p>We checked all three searches together. We counted a warning if the first study found at least 80% of the normal signal and another lab found less than 80% at a similar level. This can make gene changes hard to interpret.</p>
        <p>At Sanger only two of 26 medicines raised warnings in this range. Several methods found both. These numbers tell us which tests to repeat. They cannot tell us if a drug helps people.</p>
      </div>
      <img src="warnings.svg" width="540" height="454" alt="Warnings in ten checks at levels within blood estimates. For NCI and CTRP, one reading found two, the growth curve and ParticleGAN found six each, and other models combined found seven. At Sanger they found one, two, two and two.">
    </div>
    <p>For bicalutamide, bosutinib, nilotinib and temozolomide, Sanger had growth data near both levels. We still need to check brain cells.</p>
    <p>We filtered for estimated blood levels after scoring the original lists. The last row combines models without generated cell profiles. The chart shows the ParticleGAN run that finished without a restart.</p>
    <details><summary>See the numbers</summary><div class="table-scroll">{figures.warnings().table()}</div></details>
    <p><a href="{url}/blob/main/research/treatment/growth_transfer/README.md">Which tests could change?</a> · <a href="{url}/blob/main/research/treatment/growth_transfer/scores.csv">Source data</a> · <a href="warning-data.csv" download>All scores (CSV)</a></p>
  </details>
  <details id="blood-data">
    <summary>What did the earlier blood studies tell us?</summary>
    <p>For adapalene and estriol, the lab used more drug than the total measured in blood. For trimethobenzamide, we still need a second gene reading and the amount of drug that was free in blood. All three comparisons stay open.</p>
    <p>Some studies measured all of the drug in blood. Only part may be free. If even the total is below the lowest lab level, we know to look for a lower test. That still counts as missing data.</p>
    <p><a href="{url}/blob/main/research/treatment/exposure_gaps/README.md">What changed for each medicine</a> · <a href="blood.csv" download>Measurements and sources (CSV)</a></p>
  </details>
  <details id="binding">
    <summary>Could the cells have received less drug than we thought?</summary>
    <p>Yes. Some drug can stick to proteins in the dish. We checked every pair the same rules would select if less of the drug reached the cells.</p>
    <p><strong>For 18 of the 183 open cases, that could bring two readings into range.</strong> Every pair still missed the original gene target. For 141 more, there aren’t two readings to compare at any blood level.</p>
    <p>ParticleGAN flagged two drugs under these assumptions. Both fell short when we checked against the original disease pattern. We don’t know how much was free in these experiments. The results above haven’t changed.</p>
    <p><a href="{url}/blob/main/research/treatment/media_limits/README.md">What could change the result</a> · <a href="binding.csv" download>Original comparisons (CSV)</a></p>
  </details>
  <details id="people">
    <summary>What did we learn from trials in people?</summary>
    <p><strong>We found comparisons for {len(GAP_COMPARISONS)} of 183 medicines missing lab data.</strong> All ten medicines with a first comparison were tested in other populations. We checked a separate metformin study in people with early memory problems.</p>
    <p>The earlier result for valproate still stands. In moderate Alzheimer’s it didn’t slow the loss of thinking or daily skills and caused more side effects.</p>
    <p><a href="trials.html">See the people, treatments and results</a> · <a href="{url}/blob/main/research/treatment/other_trials/README.md">How we checked them</a></p>
    <h3>Earlier trial search</h3>
    <p><strong>Metformin.</strong> One recall test looked promising in people with early memory problems. The study didn’t show a clear benefit on the broader thinking test.</p>
    <p><strong>Riluzole.</strong> Daily activity scores fell in both groups. Three trials of <strong>prazosin</strong> focused on agitation. These results don’t establish that either drug protects independence.</p>
    <p>Trial results don’t fill the missing lab measurements. We checked the groups and summarized records from ClinicalTrials.gov, processed 15 and 16 December 2026.</p>
    <p><a href="{url}/blob/main/research/treatment/direct_trials/README.md">Read the earlier findings</a> · <a href="{url}/blob/main/research/treatment/direct_trials/GUIDE.md">Check each trial</a> · <a href="comparisons.csv" download>Earlier comparisons (CSV)</a> · <a href="{url}/blob/main/research/treatment/clinical_overlap/README.md">Earlier review</a></p>
  </details>
  <details id="compare">
    <summary>Which 34 drugs could we check with more data?</summary>
    <div class="data-plan">
      <div>
        <p>We have growth results for 34 medicines at lower levels. All 34 need two new gene readings in immature neural cells. These tests cannot establish whether a drug reaches the brain or preserves memory.</p>
        <p>Across the three projects, we can choose from five levels to cover 97 comparisons. Each drug needs two readings per cell type. We still need the actual results.</p>
        <p><a href="measurements.csv" download>Download the 34 follow-ups (CSV)</a> · <a href="{url}/blob/main/research/treatment/exposure_gaps/README.md#shared-measurements">Compare the three searches</a></p>
      </div>
      <img src="coverage.svg" alt="Two levels cover 93 of the 97 comparisons that need two readings. Five cover 97, with 82 reaching at least a quarter of the estimated blood peak." width="432" height="432">
    </div>
  </details>
  <details id="repeats">
    <summary>Which results had repeat measurements?</summary>
    <p><strong>All ten medicines still fell short.</strong> Looking at records for rejected tests did not supply a pair for any of the 183 medicines still missing data.</p>
    <p>We looked for a usable sample on at least two separate lab plates at each level. A quality check can’t tell us whether the samples agreed. The main gap is still a lack of gene measurements at drug levels that might be reached in people.</p>
    <p><a href="{url}/blob/main/research/treatment/exposure_gaps/README.md#repeat-measurements">How we checked the repeats</a> · <a href="repeats.csv" download>Repeat counts (CSV)</a></p>
  </details>
  <details id="first-result">
    <summary>Can one lab result save a second test?</summary>
    <p>Both levels must change gene activity enough. If one misses, we can stop for that pair.</p>
    <p><strong>In a replay of 10 complete comparisons, checking the lower level first saved 9 second readings.</strong> These all fell short in the end. We don’t know how many tests we would save on new drugs.</p>
    <p>For 7 medicines, the higher reading already missed the gene target. Adding only a lower reading cannot make that pair pass. These medicines still count as incomplete.</p>
    <p>Choose <strong>Follow-ups from a top ten</strong> below to see {len(MATCHED)} medicines that could help us compare model predictions. Each needs two new gene readings. We already have the growth results.</p>
    <p><a href="{url}/blob/main/research/treatment/first_result/README.md">How the models compared</a> · <a href="first-result.csv" download>Test order (CSV)</a> · <a href="partial.csv" download>Partial results (CSV)</a></p>
  </details>
  <span id="next-pairs"></span>
  <span id="cell-results"></span>
  <details id="panel"><summary>Explore all {len(rows)} medicines</summary>
    <div class="filters" hidden>
      <label>Medicine name or ID<input type="search" id="query" autocomplete="off" placeholder="Name or ChEMBL ID"></label>
      <label>Show<select id="subset">
        <option value="all">All medicines</option>
        <option value="added">Added medicines ({added})</option>
        <option value="follow">Growth data for follow-up ({sum(r.get("can_check", False) for r in rows)})</option>
        <option value="matched">Follow-ups from a top ten ({len(MATCHED)})</option>
        <option value="retest">Every available pair fell short ({len(change_chart.EXCLUDED)})</option>
        <option value="alone">Only one reliable level ({len(change_chart.ONE)})</option>
{fit_chart.options()}
{cost_chart.options()}
        <option value="timed">Other times within blood estimate ({len(time_chart.LEVELS)})</option>
        <option value="paired">Original two-lab plans ({len(paired_chart.BEST)})</option>
        <option value="nextpairs">Earlier growth plans ({len(NEW_PAIRS)})</option>
        <option value="lowerpairs">Moved both levels lower ({len(LOWER_PAIRS)})</option>
        <option value="fixed">Lower reading alone won’t help ({len(FIXED)})</option>
        <optgroup label="Trials across conditions">
          <option value="exposurepeak">Blood studies with free peaks ({len(exposure.PEAK)})</option>
          <option value="exposurefits">Two lab levels within a peak ({len(exposure.FITS)})</option>
          <option value="exposurerobust">Still short at every higher estimate ({len(exposure.ROBUST)})</option>
          <option value="exposurefluid">Spinal fluid review ({len(exposure.FLUID)})</option>
          <option value="proteinmatch">Same protein measured ({len(protein.MATCH)})</option>
          <option value="proteintwo">Two binding reports ({len(protein.TWO)})</option>
          <option value="proteinstable">Protein and blood checks met ({len(protein.STABLE)})</option>
          <option value="dosechecked">Both concentrations tested ({len(dose.CHECKED)})</option>
{f'          <option value="doseover">Lower combined reading passed ({len(dose.OVER)})</option>' if dose.OVER else ''}
{f'          <option value="doserepeat">Lower reading repeated ({len(dose.REPEAT)})</option>' if dose.REPEAT else ''}
{f'          <option value="doseskip">Shortcut would skip ({len(dose.SKIP)})</option>' if dose.SKIP else ''}
          <option value="rawextra">Growth samples recovered ({len(cell_growth.EXTRA)})</option>
          <option value="rawflag">Growth fell twice ({len(cell_growth.FLAG)})</option>
          <option value="rawnew">New growth comparisons ({len(cell_growth.NEW)})</option>
          <option value="screenknown">Lab gap with another test ({len(screens.KNOWN)})</option>
          <option value="screenfirst">New since earlier cell search ({len(screens.FIRST)})</option>
          <option value="screensalt">Extra results using salt forms ({len(screens.SALT)})</option>
          <option value="screensignal">Early signals in other tests ({len(screens.SIGNAL)})</option>
{peaks.option()}
          <option value="peakgroup">Study group blood levels ({len(peaks.GROUP)})</option>
          <option value="clocknew">Delayed warning at two levels ({len(clock.NEW)})</option>
          <option value="clockpair">Time series at two levels in range ({len(clock.PAIR)})</option>
          <option value="clockmissing">Time series for incomplete results ({len(clock.MISSING)})</option>
          <option value="markerpair">{escape(marker.STORY['follow'])} ({len(marker.LOCAL)})</option>
          <option value="markerflag">{escape(marker.STORY['word'])} ({len(marker.HIT)})</option>
          <option value="markerwarn">Repeated one-hour warning at any level ({len(marker.WARN)})</option>
          <option value="markerblood">One-hour test twice in range ({len(marker.BLOOD)})</option>
          <option value="againfirst">Positive first plate at 10 µM ({len(again.FIRST)})</option>
          <option value="againboth">Positive on both plates at 10 µM ({len(again.AGAIN)})</option>
          <option value="formmatch">Product also tested ({len(forms.RELATED)})</option>
          <option value="hiddenall">Inside the results tables ({len(hidden.WIDE)})</option>
          <option value="hiddenitem">First result only in separate count ({len(hidden.ITEM)})</option>
          <option value="humanfirst">First result in added trials ({len(more_trials.FIRST)})</option>
          <option value="humantarget">Added trials in relevant patients ({len(more_trials.DIRECT)})</option>
          <option value="gaptrial">Lab gap with a comparison ({len(GAP_COMPARISONS)})</option>
          <option value="firsttrial">Added since original search, lab gap ({len(FIRST_GAP)})</option>
          <option value="anytrial">All trial searches, main count ({len(ALL_COMPARISONS)})</option>
          <option value="wider">Earlier parallel search ({len(ADDITIONAL)})</option>
          <option value="seriousterms">Serious events reported ({len(SERIOUS_TERMS)})</option>
        </optgroup>
        {cell_tests.filters()}
        <optgroup label="Earlier trial search">
          <option value="openPair">Earlier comparisons for gaps ({len(OPEN_COMPARABLE)})</option>
          <option value="comparable">Earlier comparable groups ({len(COMPARABLE)})</option>
          <option value="trial">Earlier trial mentions ({trials})</option>
        </optgroup>
        <option value="donors">Separate gene test ({len(DONORS)})</option>
        <option value="sourcecheck">Blood studies we checked ({len(SOURCE_CHECK)})</option>
        <option value="changes">Earlier blood estimates disagree ({changes})</option>
        <option value="newtests">New pairs to test ({len(EXTRA_TESTS)})</option>
        <option value="caution">Growth warnings on earlier plans ({len(CONFLICTS)})</option>
        <option value="backed">Earlier plans with growth data in two screens ({len(COVERED)})</option>
        <option value="recent">Recent blood studies ({len(ADDED_BLOOD)})</option>
        <option value="reviewed">Blood studies we added ({reviewed})</option>
        {cheapest}{groups}
        <optgroup label="Repeat measurements">{quality_filters}</optgroup>
        <optgroup label="What’s missing?">{gaps}</optgroup>
        <optgroup label="Earlier tests">
          <option value="ten">Top ten in a ranking</option>
          <option value="main">Gene change at 10 µM</option>
          <option value="growth">Gene change and growth ≥80% at 10 µM</option>
          <option value="dose">Gene change at both fixed levels</option>
          <option value="peak">Gene change twice within blood range</option>
        </optgroup>
      </select></label>
      <label>Sort by<select id="ranking"><option value="name">Name (A–Z)</option><optgroup label="Model rankings">{choices}</optgroup></select></label>
      <button id="reset-panel" type="button">Reset</button>
    </div>
    <p id="selection" role="status">All {len(rows)} medicines in alphabetical order.</p>
    <details class="key">
      <summary>Show early lab readings</summary>
      <p>We compared models on {len(rows) - added} medicines. The {added} additions lacked a measurement at 10 µM, so they have no model rank. A high rank or a gene change in one test was never enough to select a drug.</p>
      <p><strong>Gene change</strong> shows whether the change met our target. We compared 10 µM and a lower level (1–1.2 µM) after 24 hours. The earlier reading used 10 µM after six hours.</p>
      <p><strong>Growth</strong> compares cancer cells exposed to the drug near 10 µM with untreated cells. We used the middle result across cell lines and, for COPD, also checked lung cancer cells. Growth above 80% cannot establish safety.</p>
      <p>The final result uses two levels within the estimated blood range. These may differ from the fixed levels in this early test.</p>
    </details>
    <div class="panel-scroll" tabindex="0" role="region" aria-label="Medicine results">
      <table id="drug-data">
        <caption>Product listings · CA for Canada and US for the United States</caption>
        <thead><tr><th scope="col">Medicine</th><th scope="col">Result</th><th scope="col">Why</th><th scope="col" class="early">Gene change</th><th scope="col" class="early">Lower level</th><th scope="col" class="early">Earlier</th><th scope="col" class="early">Growth</th></tr></thead>
        <tbody>{"".join(row(r) for r in ordered)}</tbody>
      </table>
    </div>
    <p class="downloads"><a href="decisions.csv" download>Download all {len(rows)} results (CSV)</a> · <a href="medicines.csv" download>Original lab data and rankings</a> · <a href="{url}/blob/main/research/treatment/extended/products.csv">Product IDs and routes</a> · <a href="{url}/blob/main/research/treatment/common_levels/README.md">Which measurements are missing?</a> · <a href="measurements.csv" download>Follow-up measurements (CSV)</a> · <a href="comparisons.csv" download>Earlier comparisons (CSV)</a> · <a href="trials.csv" download>Earlier trial links (CSV)</a> · <a href="estimates.csv" download>Compare blood estimates (CSV)</a> · <a href="{url}/blob/main/research/treatment/clinical_levels/sources.csv">New blood studies</a> · <a href="{url}/blob/main/research/treatment/bounds/ranges.csv">Earlier estimates</a></p>
  </details>
</section>"""
