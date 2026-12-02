"""Extract matched-effect values from van der Kant et al., Figure 6B–D.

The source is page 10 of PMC6414424.1/mmc5.pdf. Poppler's pdftocairo
preserves the published fitted curves as SVG polylines. Output values are
descriptive interpolations of these curves, measured in separate cell assays.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PDF_SHA256 = "c21d53dcb037cf34ff73c400a0f0dda456eda59a09ed9a69ad89c6adcb699685"
MATCHED_TAU = 0.5


@dataclass(frozen=True)
class Panel:
    """Axis ticks and polyline starting points in published PDF page coordinates."""

    left_log_nm: int
    left_x: float
    right_x: float  # Three decades above the left tick in all three panels.
    zero_y: float
    one_y: float
    start_x: float
    start_y: tuple[float, float, float]  # black tau, red neuronal ATP, blue glial ATP


PANELS = {
    "atorvastatin": Panel(
        1, 336.08, 392.925, 177.997, 146.016, 345.875, (146.977, 143.375, 145.777)
    ),
    "simvastatin": Panel(
        1, 336.08, 392.925, 277.449, 245.473, 345.875, (243.914, 248.949, 242.875)
    ),
    "efavirenz": Panel(
        2, 336.613, 392.504, 375.672, 352.086, 342.430, (353.109, 346.504, 352.793)
    ),
}


def source_curves(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("Expected the published PMC6414424.1/mmc5.pdf")
    with tempfile.TemporaryDirectory() as directory:
        svg = Path(directory) / "figure.svg"
        subprocess.run(
            ["pdftocairo", "-f", "10", "-l", "10", "-svg", str(pdf), str(svg)],
            check=True,
        )
        document = ET.parse(svg)
    curves = []
    for path in document.iter("{http://www.w3.org/2000/svg}path"):
        # Long fitted lines comprise dozens of linear segments. This omits the
        # much shorter shafts and caps of error bars, axes, and point markers.
        commands = path.get("d", "").split()
        if len(commands) < 90 or commands[0] != "M" or set(commands[3::3]) != {"L"}:
            continue
        style = dict(
            entry.split(":", 1)
            for entry in path.get("style", "").split(";")
            if ":" in entry
        )
        stroke = path.get("stroke", style.get("stroke", ""))
        channels = re.fullmatch(
            r"rgb\(\s*([\d.]+)%\s*,\s*([\d.]+)%\s*,\s*([\d.]+)%\s*\)", stroke
        )
        if channels is None:
            continue
        red, green, blue = map(float, channels.groups())
        if max(red, green, blue) < 1:
            color = "black"
        elif red > 90 and green < 30 and blue < 15:
            color = "red"
        elif red < 45 and green < 80 and blue > 90:
            color = "blue"
        else:
            continue
        transform = path.get("transform", "")
        if not transform.startswith("matrix("):
            continue
        a, b, c, d, e, f = np.fromstring(transform[7:-1].replace(",", " "), sep=" ")
        vertices = np.array(list(zip(commands[1::3], commands[2::3])), dtype=float)
        curves.append((color, vertices @ [[a, b], [c, d]] + [e, f]))
    return curves


def read_panel(curves, panel):
    lines = []
    for color, y in zip(("black", "red", "blue"), panel.start_y, strict=True):
        start = np.array([panel.start_x, y])
        matches = [
            points
            for stroke, points in curves
            if stroke == color and np.max(abs(points[0] - start)) < 0.05
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {color} fitted curve at {start}, found {len(matches)}"
            )
        lines.append(matches[0])
    tau, neuron, astrocyte = lines
    target_y = panel.zero_y + MATCHED_TAU * (panel.one_y - panel.zero_y)
    if np.any(np.diff(tau[:, 1]) < -1e-6) or not tau[0, 1] <= target_y <= tau[-1, 1]:
        raise ValueError("Expected a decreasing relative tau curve crossing the target")
    x = np.interp(target_y, tau[:, 1], tau[:, 0])
    log_nm = panel.left_log_nm + 3 * (x - panel.left_x) / (panel.right_x - panel.left_x)

    def relative_value(points):
        if (
            np.any(np.diff(points[:, 0]) < -1e-6)
            or not points[0, 0] <= x <= points[-1, 0]
        ):
            raise ValueError(
                "Matched concentration falls outside a monotone concentration axis"
            )
        signed_y = np.interp(x, points[:, 0], points[:, 1]) - panel.zero_y
        return round(float(signed_y / (panel.one_y - panel.zero_y)), 4)

    return {
        "nominal_concentration_uM": round(float(10**log_nm / 1000), 3),
        "relative_neuronal_pThr231_tau_over_total_tau": relative_value(tau),
        "relative_neuronal_ATP": relative_value(neuron),
        "relative_astrocyte_ATP": relative_value(astrocyte),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Archived PMC6414424.1/mmc5.pdf")
    curves = source_curves(parser.parse_args().pdf)
    print(
        json.dumps(
            {drug: read_panel(curves, panel) for drug, panel in PANELS.items()},
            indent=2,
            allow_nan=False,
        )
    )
