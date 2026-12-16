"""Publish the same laboratory reliability check on Pages and GitHub."""

from charts import BLUE, INK, MUTED, Chart, box, read, text


def chart():
    source = "plate_order/orders.csv"
    data = {(r["task"], r["method"]): r for r in read(source) if r["scope"] == "all"}
    labs = ["10 µM", "Lower"]

    def value(task, key):
        row = data.get((task, key))
        if row is None and key.startswith("ParticleGAN for pairs"):
            row = data.get((task, key + " reversed"))
        if row is None:
            raise ValueError("No run " + key)
        return f"{100 * float(row['agreement']):.1f}%"

    retried = ("10 µM", "ParticleGAN for pairs reversed") in data
    names = [
        ("First plate", "Lab repeats"),
        ("Other cells", "Other cells"),
        ("Ridge for pairs", "Regression"),
        ("ParticleGAN for pairs", "ParticleGAN 1"),
        ("ParticleGAN for pairs repeat", "ParticleGAN 2"),
    ]
    rows = [(title, *(value(task, key) for task in labs)) for key, title in names]
    cols = ("Comparison", "High level", "Lower levels")
    marks = [
        text(22, 109, cols[0], size=20, weight=700),
        text(318, 109, cols[1], size=20, weight=700, anchor="middle"),
        text(454, 109, cols[2], size=20, weight=700, anchor="middle"),
    ]
    for i, row in enumerate(rows):
        y = 144 + 45 * i
        marks.extend(
            [
                box(
                    12,
                    y - 24,
                    516,
                    41,
                    "#dceafa" if i == 0 else "#fff" if i % 2 else "#eaf0f5",
                    5,
                ),
                text(22, y + 3, row[0], size=21, weight=700 if i == 0 else 500),
            ]
        )
        for x, v in zip((318, 454), row[1:], strict=True):
            marks.append(
                text(
                    x,
                    y + 3,
                    v,
                    anchor="middle",
                    size=21,
                    weight=700,
                    fill=BLUE if i == 0 else INK,
                )
            )
    marks.extend(
        [
            text(
                21,
                365,
                "The high level was 10 µM. Each pair shared a level.",
                size=18,
                fill=MUTED,
            ),
            text(
                21,
                392,
                "Both high-level ParticleGAN runs needed a retry."
                if retried
                else "The two ParticleGAN rows use different random seeds.",
                size=18,
                fill=MUTED,
            ),
        ]
    )
    return Chart(
        "Which drug changed gene activity more?",
        "How often the order agreed. Guessing averages 50%.",
        cols,
        rows,
        marks,
        414,
        source,
    )
