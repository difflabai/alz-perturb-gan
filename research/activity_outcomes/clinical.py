"""Describe function and cognition together; allow all excluded enrollees either status."""

from analyze import write
from records import participants


def summarize():
    data = participants()
    results = []
    for name, d, n in [
        ("minimal WMH", data[data.wmh.eq(0)], 206),
        ("moderate WMH", data[data.wmh.eq(1)], 94),
        ("all", data, 300),
    ]:
        both = int((~d.adl_loss & ~d.cog_loss).sum())
        unknown = n - len(d)
        results.append(
            {
                "group": name,
                "enrolled": n,
                "assessed": len(d),
                "excluded": unknown,
                "maintained_both": both,
                "maintained_adl_only": int((~d.adl_loss & d.cog_loss).sum()),
                "maintained_cognition_only": int((d.adl_loss & ~d.cog_loss).sum()),
                "lost_both": int((d.adl_loss & d.cog_loss).sum()),
                "adl_change": d.adl_change.mean(),
                "cog_change": d.cog_change.mean(),
                "itch_or_rash_in_file": int(d.itch_or_rash.sum()),
                "assessed_rate": both / len(d),
                "enrolled_lower": both / n,
                "enrolled_upper": (both + unknown) / n,
            }
        )
    write("clinical", results)
    a, b = results[:2]
    write(
        "wmh_comparison",
        [
            {
                "assessed_minimal_minus_moderate": a["assessed_rate"]
                - b["assessed_rate"],
                "enrolled_lower": a["enrolled_lower"] - b["enrolled_upper"],
                "enrolled_upper": a["enrolled_upper"] - b["enrolled_lower"],
            }
        ],
    )


if __name__ == "__main__":
    summarize()
