"""Register two-seed predictions and fixed baselines with the common scorecard."""

from collections import defaultdict

from iteration_scope import local_imports, require_local

with local_imports():
    import transfer_inputs as src
require_local(src)

ROUND = src.HERE.parents[1] / "rounds" / "2026-12-22-ranking-transfer"
SCOPE = {
    "copd": "breathing and daily activity in COPD",
    "osteo": "fractures in osteoporosis",
    "alz": "daily skills in Alzheimer’s",
}[src.HELD]
CONTROLS = {
    "starter": "Best starting rule",
    "equal": "Equal weights",
    "mean_elite": "Average of the top 24",
    "difference": "Average difference",
    "ridge": "Ridge regression",
    "enrolled": "Trial size",
    "random": "Random proposals",
    "local": "Small changes to the best 24",
}
VERSIONS = {
    "release": "ParticleGAN 0.19.1",
    "spacing": "Initial distance change",
    "precision": "Precision change",
    "combined": "Both changes",
}
VIEWS = {
    "target": "Target",
    "gene": "First position",
    "balanced": "Both directions",
    "short": "1,024 tokens",
    "decoded": "8,192 tokens",
}
METHODS = {"generated": "Generated", "direct": "Measured", "projected": "Compressed"}


def label(name):
    if name in CONTROLS:
        return CONTROLS[name]
    if name in VERSIONS:
        return VERSIONS[name]
    if name == "delta_generated":
        return "First position minus reference on generated tissue"
    bits = name.split("_")
    return (
        VIEWS[bits[0] if len(bits) == 2 else "target"]
        + " · "
        + METHODS[bits[-1]].lower()
        + " tissue"
    )


def key(name):
    if name in VERSIONS:
        return ("both", name, "both", "1200")
    return ("both", name, "both" if name in {"random", "local"} else "", "")


def register(predictions, check):
    eligible = {key(k): label(k) for k in [*CONTROLS, *src.FEATURES, *VERSIONS]}
    picks = defaultdict(list)
    for r in predictions:
        ident = tuple(str(r[k]) for k in ("scope", "method", "run", "step"))
        if ident in eligible and str(r["picked"]) == "True":
            picks[eligible[ident]].append(r["parent"])
    if {len(p) for p in picks.values()} != {src.SLOTS[src.HELD]} or not {
        label(k) for k in [*CONTROLS, *src.FEATURES]
    } <= set(picks):
        raise ValueError("Missing baseline")
    missing = [v for k, v in VERSIONS.items() if v not in picks]
    note = (
        " Incomplete at 1,200 updates with two seeds — " + ", ".join(missing) + "."
        if missing
        else ""
    )
    meta = {
        "title": "Can other diseases help us rank drugs for " + SCOPE + "?",
        "design": "Retrospective. We chose 16 weights on the other two diseases. ParticleGAN tried to improve on 64 starting rules in 1,200 updates. The distance and precision changes are separate software checks."
        + note,
        "endpoint": "A reported favorable statistical comparison for "
        + SCOPE
        + " in the first eligible study. Larger benefits, repeat evidence and harms are separate checks.",
        "source": "research/treatment/current_v17/RANK_TRANSFER_PLAN.md",
    }
    src.store_json(ROUND / "round.json", meta, check)
    src.store_json(ROUND / "picks.json", picks, check)
    return picks
