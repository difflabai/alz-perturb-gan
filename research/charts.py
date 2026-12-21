"""Static figures for GitHub and Pages. The same rows supply the HTML data tables."""

import csv
import gzip
from dataclasses import dataclass
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent / "treatment"
INK = "#182b44"
MUTED = "#435a73"
BLUE = "#0665b0"
SLATE = "#617891"
PALE = "#dbe8f2"
ACCENT = "#99500b"


def read(path):
    reader = gzip.open if path.endswith(".gz") else open
    with reader(HERE / path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def text(x, y, label, *, size=19, weight=400, fill=INK, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">{escape(str(label))}</text>'
    )


def box(x, y, width, height, fill, radius=0):
    return (
        f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" '
        f'rx="{radius}" fill="{fill}"/>'
    )


@dataclass
class Chart:
    title: str
    subtitle: str
    columns: tuple
    rows: list
    marks: list
    height: int
    source: str

    def svg(self):
        description = ". ".join(
            ", ".join(
                f"{key} {value}" for key, value in zip(self.columns, row, strict=True)
            )
            for row in self.rows
        )
        return "\n".join(
            [
                (
                    '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title description" '
                    f'viewBox="0 0 540 {self.height}" width="810" height="{self.height * 1.5:g}" '
                    'font-family="Arial, Liberation Sans, sans-serif">'
                ),
                f'<title id="title">{escape(self.title)}</title>',
                f'<desc id="description">{escape(self.subtitle)}. {escape(description)}.</desc>',
                box(0, 0, 540, self.height, "#f3f7fb", 14),
                text(24, 39, self.title, size=24, weight=700),
                text(24, 68, self.subtitle, size=18, fill=MUTED),
                *self.marks,
                "</svg>\n",
            ]
        )

    def table(self):
        headings = "".join(
            f'<th scope="col">{escape(item)}</th>' for item in self.columns
        )
        rows = []
        for label, *values in self.rows:
            cells = "".join(
                f'<td data-label="{escape(key)}">{escape(str(value))}</td>'
                for key, value in zip(self.columns[1:], values, strict=True)
            )
            rows.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
        return (
            f"<table><caption>{escape(self.title)}</caption><thead><tr>{headings}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )


def bars(
    title,
    subtitle,
    source,
    columns,
    observations,
    *,
    maximum,
    minimum=0,
    threshold=None,
    label_width=182,
    footnote="",
):
    """Draw a linear axis from the actual zero, including any negative readings."""
    start, stop = 24 + label_width, 439

    def scale(value):
        if not minimum <= value <= maximum:
            raise ValueError(f"Outside the plotted range: {value}")
        return start + (stop - start) * (value - minimum) / (maximum - minimum)

    marks, rows = [], []
    zero = scale(0)
    y = 112
    for label, value, display, highlight in observations:
        end = scale(value)
        rows.append((label.replace("-\n", "-"), display))
        lines = label.split("\n")
        for i, line in enumerate(lines):
            marks.append(
                text(
                    24, y + 6 + 19 * i - 9 * (len(lines) - 1), line, size=18, weight=600
                )
            )
        marks.extend(
            [
                box(start, y, stop - start, 1, PALE),
                box(
                    min(end, zero),
                    y - 9,
                    abs(end - zero),
                    18,
                    BLUE if highlight else SLATE,
                ),
                text(516, y + 7, display, weight=700, anchor="end"),
            ]
        )
        y += 51
    marks.append(box(zero - 0.8, 89, 1.6, y - 116, MUTED))
    if threshold is not None:
        marks.append(box(scale(threshold) - 1, 89, 2, y - 116, ACCENT))
    if footnote:
        marks.extend(
            [
                box(24, y - 15, 492, 1, PALE),
                text(24, y + 17, footnote, size=17.5, fill=MUTED),
            ]
        )
        y += 40
    return Chart(title, subtitle, columns, rows, marks, y - 8, source)
