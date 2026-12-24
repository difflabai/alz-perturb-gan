"""Check the published aggregate arithmetic using only the Python standard library.

This intentionally does not import trainer, scorer or any numeric package.
A consistent aggregate cannot authenticate its biological source. Reproduction
of the count extraction and study inputs is described in REPLAY.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b, label):
    require(isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10), label)


def rms(vals):
    return sqrt(mean(float(x) ** 2 for x in vals))


def read(root, key):
    with (root / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def report(root, key):
    return json.loads((root / (key + ".json")).read_text())


def marker(root):
    rows = read(root, "marker")
    src = report(root, "marker")
    checks = report(root, "marker_checks")
    stages = read(root, "seaad_stages")
    require(
        (src["feature"], src["primary_rows"], src["matched_pairs"])
        == ("ENSG00000258227", 64816, 223),
        "Unexpected input",
    )
    require(
        [int(x["donors"]) for x in stages] == [4, 5, 9, 19]
        and sum(int(x["cells"]) for x in stages) == 17032,
        "SEA-AD development panel",
    )
    depth = read(root, "depth")
    for row in rows + depth:
        close(
            float(row["a"]) - float(row["b"]), row["difference"], "Contrast arithmetic"
        )
        require(
            0 <= int(row["positive_pairs"]) <= int(row["total_pairs"]), "Pair counts"
        )
        require(float(row["lo"]) <= float(row["hi"]), "Interval order")
    primary = {
        r["measure"]: r for r in rows if r["comparison"] == "Alzheimer vs control"
    }
    for r in primary.values():
        require([int(r[k]) for k in ("n_a", "n_b")] == [325, 260], "Donor count")
    check = checks["psychad_detection"]
    for suffix, key in (("case", "a"), ("control", "b")):
        close(
            check["detected_" + suffix],
            primary["detected"][key],
            "Positive distribution",
        )
        close(
            check["detected_" + suffix] * check["intensity_" + suffix],
            primary["log"][key],
            "Mean intensity",
        )
    close(checks["psychad_max_error"], 0, "HDF5 comparison")
    for key in ("psychad_detection", "seaad_subtypes"):
        r = checks[key]
        close(
            sum(r[k] for k in ("frequency", "intensity", "unassigned")),
            r["difference"],
            "Accounting",
        )
    close(
        float(stages[-1]["log_mean"]) - float(stages[0]["log_mean"]),
        checks["seaad_subtypes"]["difference"],
        "Stage difference",
    )
    close(depth[0]["difference"], primary["detected"]["difference"], "Threshold")
    panel = read(root, "reference_panel")
    require(
        len({r["reference_symbol"] for r in panel}) == len(panel) == 100,
        "Repeated reference gene",
    )
    require(
        not any(r["reference_symbol"] == "CLEC5A" for r in panel),
        "Marker in reference panel",
    )
    for k in ("detected", "log"):
        x = checks["matched_panel"][k]
        close(x["marker"] - x["reference_panel"], x["residual"], "Matched change")
    cache = report(root, "scale")
    for n, payload, latent in [
        (cache["rows"], "dense_float32_bytes", "cache_payload_bytes"),
        (cache["atlas_cells_assumed"], "atlas_panel_bytes", "atlas_cache_bytes"),
    ]:
        close(cache[payload], n * cache["input_gene_count"] * 4, "Panel bytes")
        close(cache[latent], n * cache["width"] * 2, "Cache bytes")
    print(
        f"PsychAD detection difference {100 * float(primary['detected']['difference']):+.2f} percentage points."
    )


STEPS = {"original": [5000, 10000, 20000], "cv": [750, 1500, 3000]}
FOLDS = {"original": ["original"], "cv": ["0", "1", "2"]}
ARMS = {"original": ["archived", "pca", "jepa"], "cv": ["pca", "jepa", "recon", "raw"]}
MEANS = ["pooled", "observed"]
STAGES = ["not_ad", "low", "intermediate", "high"]


def training(root):
    fits = read(root, "training")
    unique = {(r["fold"], r["arm"], r["seed"]) for r in fits}
    expected = {
        (f, a, str(s))
        for k in FOLDS
        for f in FOLDS[k]
        for a in ARMS[k]
        if a != "archived"
        for s in range(5)
    }
    require(
        len(fits) == len(unique) == 70 and unique == expected,
        "Missing training receipt",
    )
    masked = read(root, "masking")
    lookup = {(r["fold"], r["arm"], r["seed"]): r for r in masked}
    require(len(masked) == len(lookup) == 44, "Mask checks")
    for r in fits:
        fold, arm, s = r["fold"], r["arm"], r["seed"]
        study = "original" if fold == "original" else "cv"
        require(int(r["steps"]) == STEPS[study][-1], "Partial fit")
        require(
            r["release"] == ("0.9.7" if study == "original" else "0.20.0"),
            "Wrong version",
        )
        require(
            all(
                isfinite(float(r[x])) and float(r[x]) > 0
                for x in ("grad_g", "grad_theta")
            ),
            "Generator gradient",
        )
        if arm in ("recon", "jepa"):
            z = lookup[fold, arm, s]
            require(
                z["checkpoint_sha256"] == r["encoder_sha256"]
                and float(z["whitening_max_abs_error"]) < 0.001,
                "Encoder provenance",
            )
        pair = [p for p in fits if p["fold"] == fold and p["seed"] == s]
        for key in ("initial_g", "initial_prior", "device", "initial_d"):
            vals = {p[key] for p in pair if key != "initial_d" or p["arm"] != "raw"}
            require(len(vals) == 1 and "" not in vals, "Unpaired starting point")


def components(root):
    rows = read(root, "components")
    p = report(root, "permutation")
    base = {r["arm"]: r for r in rows}
    require(
        len(base) == len(rows) and set(MEANS + ["shrinkage"]) <= set(base),
        "Component coverage",
    )
    for r in rows:
        close(
            sum(float(r[k]) for k in ("within_mse", "centroid_mse", "stage_mse")),
            float(r["profile_rmse"]) ** 2,
            "Squared error accounting",
        )
        close(
            100 * (1 - float(r["profile_rmse"]) / float(r["own_centroid_rmse"])),
            r["gain_using_stage_pct"],
            "Centroid comparison",
        )
        require(0 <= int(r["permutations_as_good"]) <= 23, "Stage relabeling")
    for k, l in [("observed", "measured"), ("pooled", "pooled")]:
        close(base[k]["profile_rmse"], p[l + "_rmse"], "Observed error")
    close(
        100 * (1 - p["measured_rmse"] / p["pooled_rmse"]),
        p["gain_pct"],
        "Stage mean gain",
    )
    require(p["draws"] == 20000, "Incomplete shuffles")
    close(
        p["tail_fraction_plus_one"],
        (1 + p["at_least_as_good"]) / (p["draws"] + 1),
        "Tail fraction",
    )
    return base


def encoder_controls(root):
    source = report(root, "tissue")
    scores = source["pooled_macro_f1_pct"]
    b, s, c = [mean(scores[f"{j}{arm}"] for j in (17, 42, 73)) for arm in "BSC"]
    close(c - b, source["paired_minus_supervised_pp"], "Reported tissue gain")
    close(c - s, source["paired_minus_shuffled_pp"], "Tissue pairing control")
    close((s - b) / (c - b), source["shuffled_share_of_gain"], "Tissue denominator")
    shape = None
    for label in ("pairing", "unwhitened"):
        out = report(root, label)
        trials = read(root, label)
        wanted = [
            (f, k, x)
            for f in FOLDS["cv"]
            for k in ("pca", "recon", "jepa", "shuffled")
            for x in ([""] if k == "pca" else map(str, range(5)))
        ]
        require(
            Counter((r["fold"], r["arm"], r["seed"]) for r in trials)
            == Counter(wanted),
            "Incomplete half-count scores",
        )
        counts = Counter(
            (
                r["fold"],
                r["donors"],
                r["nuclei"],
                r["opportunities"],
                r["matched"],
                r["empty_views"],
            )
            for r in trials
        )
        require(
            len(counts) == 3
            and set(counts.values()) == {16}
            and sum(int(k[1]) for k in counts) == 37
            and sum(int(k[2]) for k in counts) == 17032,
            "Inconsistent matching",
        )
        if shape is not None:
            require(shape == counts, "Scale comparison changed cells")
        shape = counts
        for r in trials:
            require(
                int(r["opportunities"]) == 4 * int(r["nuclei"])
                and 0
                < int(r["matched"])
                <= int(r["opportunities"]) - int(r["empty_views"]),
                "Pair count",
            )
            require(
                0 <= float(r["accuracy"]) <= 1
                and abs(float(r["gap"]) - float(r["own"]) + float(r["other"])) < 1e-6,
                "Cell matching score",
            )
        stats = out["summary"]
        for arm in ("pca", "recon", "shuffled", "jepa"):
            part = [r for r in trials if r["arm"] == arm]
            for k, pub in [("accuracy", "accuracy"), ("gap", "mean_gap")]:
                value = sum(float(r[k]) * int(r["donors"]) for r in part) / sum(
                    int(r["donors"]) for r in part
                )
                close(value, stats[arm][pub], "Equal-donor score")
        gains = out["paired_minus_reference"]
        for key in ("pca", "shuffled", "recon"):
            close(
                100 * (stats["jepa"]["accuracy"] - stats[key]["accuracy"]),
                gains[key]["gain_pp"],
                "Pair gain",
            )
            require(gains[key]["lo"] <= gains[key]["hi"], "Pairing interval")
        if label == "pairing":
            passed = all(
                gains[k]["gain_pp"] >= 1 and gains[k]["lo"] > 0
                for k in ("recon", "shuffled")
            )
            require(passed == out["passes_pairing_check"], "Pairing decision mismatch")
        else:
            require(
                out["exploratory"] and "passes_pairing_check" not in out,
                "Exploratory status",
            )
        print(
            f"{label} accuracy, JEPA {100 * stats['jepa']['accuracy']:.2f}% and PCA {100 * stats['pca']['accuracy']:.2f}%."
        )


def benchmark(root):
    training(root)
    metrics = read(root, "results")
    byfold = read(root, "folds")
    seeds = read(root, "seeds")
    contrasts = read(root, "comparisons")
    decomposition = components(root)
    fkeys = Counter((r["fold"], r["arm"], int(r["step"])) for r in byfold)
    skeys = Counter((r["fold"], r["arm"], int(r["step"]), r["seed"]) for r in seeds)
    studykeys = Counter((r["study"], r["arm"], int(r["step"])) for r in metrics)
    wanted = [
        (k, a, t)
        for k in FOLDS
        for a in ARMS[k] + MEANS
        for t in ([0] if a in MEANS else STEPS[k])
    ]
    require(studykeys == Counter(wanted), "Incomplete study results")
    require(
        fkeys == Counter((f, a, t) for k, a, t in wanted for f in FOLDS[k]),
        "Incomplete folds",
    )
    require(
        skeys
        == Counter(
            (f, a, t, s)
            for k, a, t in wanted
            for f in FOLDS[k]
            for s in ([""] if a in MEANS else map(str, range(5)))
        ),
        "Incomplete seed results",
    )
    require(
        Counter((r["study"], r["reference"]) for r in contrasts)
        == Counter((k, a) for k in FOLDS for a in MEANS + ARMS[k] if a != "jepa"),
        "Comparisons",
    )
    for r in byfold:
        parts = [v for v in seeds if all(v[k] == r[k] for k in ("fold", "arm", "step"))]
        for key in ("profile_rmse", "log_rmse", "spread_rmse"):
            close(rms(x[key] for x in parts), r[key], "Per-seed pooling")
        for key in ("zero_mae", "subtype_tv"):
            close(mean(float(x[key]) for x in parts), r[key], "Per-seed average")
        close(
            mean(float(x["clec5a"]) for x in parts), r["clec5a_mean"], "Per-seed marker"
        )
        require(
            sum(float(x["clec5a"]) > 0 for x in parts) == int(r["positive"]),
            "Marker signs",
        )
    for r in metrics:
        k = r["study"]
        rows = [
            x
            for x in byfold
            if x["fold"] in FOLDS[k] and x["arm"] == r["arm"] and x["step"] == r["step"]
        ]
        close(rms(r[field] for field in STAGES), r["profile_rmse"], "Stage weighting")
        close(
            mean(float(x["clec5a_mean"]) for x in rows),
            r["clec5a_mean"],
            "Fold average",
        )
        require(
            sum(int(x["positive"]) for x in rows) == int(r["positive"]), "Fold signs"
        )
        if r["arm"] not in MEANS:
            close(
                sqrt(mean(float(x["contrast_seed_mse"]) for x in rows)),
                r["contrast_seed_rms"],
                "Seed stability",
            )
    criteria = {}
    for k in FOLDS:
        final = {
            r["arm"]: r
            for r in metrics
            if r["study"] == k and int(r["step"]) in (0, STEPS[k][-1])
        }
        ref = {r["reference"]: r for r in contrasts if r["study"] == k}
        j, p = final["jepa"], final["pca"]
        for a, r in final.items():
            if k == "cv":
                close(
                    decomposition[a]["profile_rmse"],
                    r["profile_rmse"],
                    "Decomposition versus primary",
                )
            if a == "jepa":
                continue
            close(
                100 * (1 - float(j["profile_rmse"]) / float(r["profile_rmse"])),
                ref[a]["gain_pct"],
                "Recomputed percent gain",
            )
            ratio = max(float(j[t]) / float(r[t]) for t in STAGES)
            close(ratio, ref[a]["worst_stage_ratio"], "Worst stage")
        criteria[k + "_5pct_gain"] = float(ref["pca"]["gain_pct"]) >= 5
        criteria[k + "_stages"] = float(ref["pca"]["worst_stage_ratio"]) <= 1.05
        criteria[k + "_stability"] = float(j["contrast_seed_rms"]) <= 1.05 * float(
            p["contrast_seed_rms"]
        )
        if k == "cv":
            criteria["cv_paired_interval"] = float(ref["pca"]["lo"]) > 0
            for a in ("recon", "observed"):
                criteria["cv_beats_" + a] = float(ref[a]["gain_pct"]) > 0
        else:
            criteria["original_CLEC5A_positive"] = (
                int(j["positive"]) == int(j["seeds"]) == 5
            )
        print(f"{k} gain versus PCA {float(ref['pca']['gain_pct']):+.3f}%.")
    actual = report(root, "decision")
    require(
        actual == {"criteria": criteria, "advance": all(criteria.values())},
        "Decision disagrees with public inputs",
    )
    print("Decision matches aggregate evidence. Advance =", actual["advance"])


def supplement(root):
    # No individual targets or model states are required for this audit.
    scores = {(r["study"], r["arm"], r["step"]): r for r in read(root, "results")}
    require(len(scores) == 25, "Score coverage")
    pairs = read(root, "pairs")
    require(
        Counter(frozenset([r["model"], r["reference"]]) for r in pairs)
        == Counter(map(frozenset, combinations(ARMS["cv"] + MEANS, 2))),
        "Missing contrasts",
    )
    for row in pairs:
        a, b = row["model"], row["reference"]
        x, y = [
            float(scores["cv", name, "0" if name in MEANS else "3000"]["profile_rmse"])
            for name in (a, b)
        ]
        require(
            abs(100 * (1 - x / y) - float(row["gain_pct"])) < 1e-5
            and float(row["lo"]) <= float(row["hi"])
            and 0 <= int(row["people_improved"]) <= 37
            and int(row["donors"]) == 37,
            "Recomputed pairwise errors",
        )
    runs = [k for k in scores if k[2] != "0"]
    spaces = ["pca", "jepa", "jepa_other", "recon", "recon_other"]
    for name in ("projection", "coordinates"):
        rows = read(root, name)
        expected = Counter(
            (*k, t, s)
            for k in runs
            for t in ("train", "held")
            for s in spaces + (["genes"] if name == "coordinates" else [])
        )
        observed = Counter(
            tuple(r[k] for k in ("study", "arm", "step", "target", "space"))
            for r in rows
        )
        require(observed == expected, "Missing coordinate check")
        for r in rows:
            if name == "coordinates":
                require(
                    all(0 < float(r[k]) < 1e6 for k in ("mean_rmse", "spread_rmse")),
                    "Coordinate range",
                )
                continue
            inside, outside = map(float, [r["inside_mse"], r["outside_mse"]])
            require(inside >= 0 and outside >= 0, "Component sign")
            close(inside + outside, r["full_mse"], "Projection identity")
            if r["target"] == "held":
                ref = scores[r["study"], r["arm"], r["step"]]
                close(inside + outside, float(ref["profile_rmse"]) ** 2, "Gene score")
    coverage = read(root, "coverage")
    keys = Counter((r["study"], r["arm"], r["step"]) for r in coverage)
    require(
        keys == Counter(runs + [(k, "held", "0") for k in FOLDS]),
        "Cell sample coverage",
    )
    for r in coverage:
        kind = r["study"]
        n = (
            {"cv": 17032, "original": 2270}[kind]
            if r["arm"] == "held"
            else 512 * 4 * 5 * len(FOLDS[kind])
        )
        require(
            int(r["cells"]) == n
            and int(r["below"]) + int(r["above"]) <= n
            and 0 < float(r["mean_genes"]) <= 2000
            and 0 <= float(r["frac_below"]) + float(r["frac_above"]) <= 1,
            "Cell sample totals",
        )
    measured = read(root, "detection")
    expected = [
        (k, a, s)
        for k in FOLDS
        for a in ARMS[k] + MEANS
        for s in ([""] if a in MEANS else map(str, range(5)))
    ]
    require(
        Counter((r["study"], r["arm"], r["seed"]) for r in measured)
        == Counter(expected + [("cv", "held", "")]),
        "Detection rows",
    )
    for r in measured:
        for t in STAGES:
            f = float(r[t + "_detection"])
            require(0 <= f <= 1, "Detection fraction")
            close(
                f * float(r[t + "_if_positive"] or 0),
                r[t + "_mean_log"],
                "Detection product",
            )
        close(
            float(r["high_mean_log"]) - float(r["not_ad_mean_log"]),
            r["delta_log"],
            "Log gap",
        )
        close(
            float(r["high_detection"]) - float(r["not_ad_detection"]),
            r["delta_detection"],
            "Detection gap",
        )
        close(
            sum(float(r[k]) for k in ("frequency", "intensity", "unassigned")),
            r["delta_log"],
            "Frequency accounting",
        )
    transfer = read(root, "transfer")
    require(
        Counter((r["arm"], r["seed"]) for r in transfer)
        == Counter(
            (a, s)
            for a in [*ARMS["original"], "observed"]
            for s in (
                ["0", "mean"] if a == "observed" else ["mean", *map(str, range(5))]
            )
        ),
        "Transfer coverage",
    )
    require(
        all(
            int(r["genes"]) == 1340
            and -1 <= float(r["spearman"]) <= 1
            and 0 <= float(r["sign_agreement_top100"]) <= 1
            for r in transfer
        ),
        "Transfer range",
    )
    print("Projections, feature samples, detection and transfer tables checked.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--marker-only", action="store_true")
    choice.add_argument("--controls-only", action="store_true")
    args = p.parse_args()
    marker(args.results)
    if not args.marker_only:
        encoder_controls(args.results)
    if args.controls_only:
        components(args.results)
        print("Stage controls match the public summaries.")
    elif not args.marker_only:
        benchmark(args.results)
        supplement(args.results)
