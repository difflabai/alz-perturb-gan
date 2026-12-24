"""Summarize the 70 new fits and plot all final cross-validation arms."""

from math import isfinite
from re import fullmatch

from charts import bars, read

DATE = "24 December 2026"
SLUG = "jepa"
TOPIC = "Alzheimer’s · ParticleGAN benchmark"
LINK = "See what we trained and what failed"
RESULTS = "seaad_jepa/results/"
LABELS = {
    "pooled": "Donor average",
    "raw": "Raw counts",
    "observed": "Stage averages",
    "pca": "PCA",
    "jepa": "Frozen JEPA",
    "recon": "Reconstruction",
}


def check_fits(records):
    expected = {
        (fold, method, str(seed)): ("0.9.7", 20000)
        if fold == "original"
        else ("0.20.0", 3000)
        for fold in ("original", "0", "1", "2")
        for method in (
            ("pca", "jepa") if fold == "original" else ("pca", "jepa", "raw", "recon")
        )
        for seed in range(5)
    }
    actual = {
        (r["fold"], r["arm"], r["seed"]): (r["release"], int(r["steps"]))
        for r in records
    }
    digests = {r["checkpoint_sha256"] for r in records}
    if (
        actual != expected
        or len(digests) != len(records)
        or len(records) != len(expected)
        or any(not fullmatch(r"[0-9a-f]{64}", digest) for digest in digests)
    ):
        raise ValueError(
            "Unexpected training schedule, repeated fit or missing checkpoint"
        )
    if any(
        (
            not fullmatch(r"[0-9a-f]{64}", r["encoder_sha256"])
            if r["arm"] in {"jepa", "recon"}
            else bool(r["encoder_sha256"])
        )
        for r in records
    ):
        raise ValueError("Check encoder assignments")


def scores(records):
    final = {}
    for r in records:
        if r["study"] != "cv" or r["step"] not in {"3000", "0"}:
            continue
        key = r["arm"]
        value = float(r["profile_rmse"])
        if (
            key in final
            or r["donors"] != "37"
            or value <= 0
            or not isfinite(value)
            or ((r["step"] == "0") != (key in {"pooled", "observed"}))
        ):
            raise ValueError("Expected a single final error across all 37 donors")
        final[key] = value
    if final.keys() != LABELS.keys():
        raise ValueError("Incomplete comparison")
    return final


def chart():
    check_fits(read(RESULTS + "training.csv"))
    final = scores(read(RESULTS + "results.csv"))
    return bars(
        "Error on 37 held-out donors",
        "Gene profile error   ·   Lower is better",
        RESULTS + "results.csv",
        ("Prediction method", "Profile RMSE"),
        [
            (label, final[key], f"{final[key]:.5f}", key == "jepa")
            for key, label in LABELS.items()
        ],
        maximum=0.32,
        label_width=154,
        footnote="Four ParticleGAN critics and two measured averages",
    )
