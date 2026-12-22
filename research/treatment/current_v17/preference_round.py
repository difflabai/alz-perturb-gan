"""Register the original objective at 1200 steps before inspecting its outcomes."""

from collections import defaultdict

from iteration_scope import local_imports, require_local

with local_imports():
    import rank_transfer_round as old
require_local(old)
s = old.src
ROUND = s.HERE.parents[1] / "rounds" / "2026-12-22-search-diversity"
TITLES = {
    "controller": "Controller",
    "alz": "Alzheimer’s settings",
    "alz_tanh": "Alzheimer’s settings with bounded outputs",
    "controller_linear": "Controller with linear outputs",
}
CONTROLS = (*old.CONTROLS, *s.FEATURES)


def key(name):
    if name in CONTROLS:
        return ("original", *old.key(name)[1:])
    return ("original", name, "both", "1200")


def register(predictions, check):
    names = {**{v: old.label(v) for v in CONTROLS}, **TITLES}
    eligible = {key(k): v for k, v in names.items()}
    picks = defaultdict(list)
    for item in predictions:
        ident = tuple(str(item[k]) for k in ("scope", "method", "run", "step"))
        if ident in eligible and str(item["picked"]) == "True":
            picks[eligible[ident]].append(item["parent"])
    if (
        {len(set(v)) for v in picks.values()} != {s.SLOTS[s.HELD]}
        or {len(v) for v in picks.values()} != {s.SLOTS[s.HELD]}
        or not {names[k] for k in CONTROLS} <= set(picks)
    ):
        raise ValueError("Unexpected shortlist")
    missing = [v for v in TITLES.values() if v not in picks]
    text = (
        " At least one run stopped early for " + ", ".join(missing) + "."
        if missing
        else ""
    )
    meta = {
        "title": "Can a wider search improve our picks for " + old.SCOPE + "?",
        "design": "Retrospective. We gave ParticleGAN the same 24 examples under four settings. Only complete pairs at 1,200 updates on the published release appear here. The effect size and software checks are separate."
        + text,
        "endpoint": "A favorable statistical comparison for "
        + old.SCOPE
        + " in the largest eligible study after the updated review. We check repeat results and harms separately.",
        "source": "research/treatment/current_v17/PREFERENCE_PLAN.md",
    }
    s.store_json(ROUND / "round.json", meta, check)
    s.store_json(ROUND / "picks.json", picks, check)
    return picks
