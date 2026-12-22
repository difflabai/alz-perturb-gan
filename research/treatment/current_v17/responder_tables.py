"""Regenerate the model comparison in RESPONDERS_METHODS.md from locked scores."""

import argparse
import csv
import json
import statistics
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META = ROOT / "RESPONDERS_METHODS.md"
START = "<!-- begin score tables -->"
STOP = "<!-- end score tables -->"
PANELS = [["Seven overall ratings", "responders"]]
MODEL = "smooth_3000"
LABEL = {
    "origin": "Line through zero",
    "zero": "Predict no difference",
    "local": "Nearby trial differences",
    "normal": "Normal distribution",
    "entropy": "Maximum entropy",
    "smooth_linear_3000": "Line through generated pairs",
    "arm_near": "Nearby measured arms",
    "arm_line": "Line through measured arms",
    "arm_shape": "Increasing curve through measured arms",
    "previous": "ParticleGAN using the difference",
    MODEL: "ParticleGAN",
    "plain_3000": "ParticleGAN without added noise",
    "unpaired_3000": "ParticleGAN with broken pairs",
}


def read(folder, tag, hashes):
    source = folder / (tag + ".csv")
    if sha256(source.read_bytes()).hexdigest() != hashes[tag]:
        raise ValueError(f"Changed {source}")
    with source.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def show(x):
    return f"{float(x):.2f}".replace("-", "−")


def results(folder, side):
    meta = json.loads((folder / "evaluation.json").read_bytes())
    hashes = meta["tables"]
    scores = read(folder, "errors", hashes)
    main = {r["method"]: r for r in scores if r["scope"] == "all"}
    ref = meta["scopes"]["all"]["reference"]
    best = main[ref]
    current = main[MODEL]
    assert abs(float(current["mae"]) - meta["scopes"]["all"]["error"]) < 1e-10
    tag = LABEL[ref]
    g = int(current["groups"])
    out = [
        f"### {'ParticleGAN given both group averages' if side else 'ParticleGAN given the difference alone'}",
        "",
        f"The strongest comparison is **{tag}**. The model’s average error minus this comparison is **{show(best['difference'])}** per 100. The middle 95% of group resamples run from {show(best['lower'])} to {show(best['upper'])}. ParticleGAN had a smaller average miss in {best['better_groups']} of {g} groups. **{'Passed' if meta['scopes']['all']['passes'] else 'Did not pass'} the decision rule.**",
        "",
        "| Method | Average miss | Right direction | False alarms at five | Misses at five |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in [
        MODEL,
        "unpaired_3000",
        "plain_3000",
        "smooth_linear_3000",
        "arm_near",
        "arm_line",
        "arm_shape",
        "origin",
        "local",
        "normal",
        "entropy",
        "zero",
    ]:
        if name not in main:
            continue
        r = main[name]
        out.append(
            f"| {LABEL[name]} | {show(r['mae'])} | {r['correct']}/{r['trials']} | {r['false_five']} | {r['missed_five']} |"
        )
    learning = ", ".join(
        show(main["smooth_" + step]["mae"]) for step in ("750", "1500", "3000")
    )
    seeds = " and ".join(
        show(main[MODEL + "_" + seed]["mae"]) for seed in ("22", "251")
    )
    loc = folder.relative_to(ROOT)
    out += [
        "",
        f"After 750, 1,500 and 3,000 updates the average misses were {learning} per 100, respectively. At 3,000 updates the two seeds alone scored {seeds}. See [all methods]({loc}/errors.csv), [trial forecasts]({loc}/graded.csv), [groups]({loc}/by_group.csv) and [omissions]({loc}/omission.csv).",
    ]
    lock = json.loads((folder / "lock.json").read_bytes())
    assert sha256((folder / "lock.json").read_bytes()).hexdigest() == meta["fit"]
    runs = read(
        folder, "runs", {k.removesuffix(".csv"): v for k, v in lock["outputs"].items()}
    )
    final = [x for x in runs if x["method"] == "smooth" and int(x["step"]) == 3000]
    if len(final) != g * 2:
        raise ValueError("Missing final fits")

    def median(k):
        return show(statistics.median(float(x[k]) for x in final))

    out += [
        "",
        f"Across the {2 * g} final fits, the median standard deviation of the generated response was {median('y_sd')} on a scale with training standard deviation 1. Median correlation was {median('rho')} in generated pairs and {median('target_rho')} in training pairs. [Fit diagnostics]({loc}/runs.csv)",
    ]
    if side:
        t = next(
            r
            for r in read(folder, "arms", hashes)
            if r["scope"] == "all" and r["method"] == MODEL
        )
        out += [
            "",
            f"The [individual arm estimates]({loc}/arms.csv) missed by {show(t['arm_mae'])} people per 100 on average. In {t['gap_smaller_than_both_errors']} of {t['trials']} trials the subtraction missed by less than either arm alone, an indication of how often the two errors canceled in part.",
        ]
    out += [
        "",
        "| Subset | Trials | Groups | ParticleGAN | Best comparison in subset | Its error |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for k, r in meta["scopes"].items():
        if k == "all":
            continue
        name = {
            "observed_magnitude": "Inside absolute range",
            "both_arms_100_plus": "At least 100 per arm",
            "at_least_20": "At least 20 per arm",
            "without_mixed": "Without mixed dementia",
            "within": "Inside training range",
            "outside": "Outside training range",
            "count_reported": "Counts reported",
            "different_or_unknown_denominators": "Different or unknown sample sizes",
            "equal_denominators": "Matching sample sizes",
        }.get(k, k.replace("_", " ").capitalize())
        out.append(
            f"| {name} | {r['trials']} | {r['groups']} | {show(r['error'])} | {LABEL[r['reference']]} | {show(r['reference_error'])} |"
        )
    return "\n".join(out)


def report():
    parts = [START]
    for heading, sub in PANELS:
        folder = ROOT / sub
        parts.append("## " + heading)
        for side in [False, True]:
            parts.append(results(folder / "arms" if side else folder, side))
    parts.append(STOP)
    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    old = META.read_text()
    if (
        old.count(START) != 1
        or old.count(STOP) != 1
        or old.index(START) > old.index(STOP)
    ):
        raise ValueError("Missing markers")
    new = old[: old.index(START)] + report() + old[old.index(STOP) + len(STOP) :]
    if args.check:
        if old != new:
            raise ValueError("Outdated results")
    else:
        META.write_text(new)


if __name__ == "__main__":
    main()
