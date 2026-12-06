"""Measure shortfall capture with membership and review capacity held fixed."""

from common import validation


def priority_scores(people, sha):
    rows = []
    for method, all_arms in validation(people, sha):
        ref = all_arms[all_arms.arm == 0]
        chosen = ref.loc[ref.priority, "event"]
        rows.append(
            {
                "method": method,
                "validation": len(all_arms),
                "slots": int(all_arms.priority.sum()),
                "reference": len(ref),
                "reference_shortfalls": int(ref.event.sum()),
                "reference_selected": len(chosen),
                "captured": int(chosen.sum()),
                "yield_fraction": chosen.mean(),
                "enrichment": chosen.mean() - ref.event.mean(),
            }
        )
    return rows
