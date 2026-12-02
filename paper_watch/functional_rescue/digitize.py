"""Read bar tops from the original, checksum-pinned Caneus et al. PDF images."""

import argparse
import csv
import hashlib
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PDF_SHA256 = "f32428cb37880065c891bb509432a28a931d5e434a3a3f5dda909dfc0f887295"

# Original 2008-pixel-wide figure coordinates. MEA blue baseline bars equal 1.
# For patch-clamp firing the final three entries give the y pixels at 0 and the
# highest labeled tick, and the value of that tick in Hz.
FIGURES = {
    "donepezil": (
        4,
        [581, 924, 1265],
        [659, 1000, 1340],
        [735, 1076, 1416],
        [1085, 1174, 1269],
        535,
        128,
        7,
    ),
    "saracatinib": (
        6,
        [565, 913, 1262],
        [640, 991, 1339],
        [718, 1067, 1416],
        [1082, 1173, 1268],
        549,
        141,
        4,
    ),
    "memantine": (
        7,
        [585, 935, 1284],
        [660, 1011, 1362],
        [739, 1089, 1438],
        [1088, 1180, 1273],
        534,
        125,
        4,
    ),
    "rolipram": (
        8,
        [512, 860, 1202],
        [590, 933, 1278],
        [666, 1011, 1354],
        [1089, 1180, 1268],
        510,
        115,
        4,
    ),
}
BLUE, ORANGE, GRAY = ([68, 114, 196], [237, 125, 49], [165, 165, 165])


def bar_edges(pixels, x, y_range, color):
    # Read a strip either side of the central error whisker. A median reduces
    # influence of compression noise and text. Find the longest continuous fill.
    xs = [x - 14, x - 10, x + 10, x + 14]
    start, end = y_range
    strip = np.median(pixels[start:end, xs, :], axis=1)
    distance = np.linalg.norm(strip - color, axis=1)
    matches = distance < np.linalg.norm(255 - np.array(color)) * 0.43
    edges = np.flatnonzero(np.diff(np.r_[False, matches, False]))
    runs = list(zip(edges[::2], edges[1::2]))
    top, bottom = max(runs, key=lambda pair: pair[1] - pair[0])
    if bottom - top < 35:
        raise ValueError(f"Cannot find filled bar near x={x}")
    return start + top, start + bottom


def gap(values):
    control, injury, treated = values
    return (treated - injury) / (control - injury)


def summarize(values, error):
    control, injury, _ = values
    if control - injury <= 2 * error:
        return "NA", "NA", "NA"
    fractions = [
        gap(values + np.array(delta))
        for delta in itertools.product([-error, error], repeat=3)
    ]
    return tuple(f"{v:.3f}" for v in (gap(values), min(fractions), max(fractions)))


def measure_figure(drug, pixels, coordinates):
    blues, oranges, grays, firing, zero, top_tick, hi = coordinates
    result = []
    baseline = np.array([bar_edges(pixels, x, (670, 1200), BLUE) for x in blues])
    origin = np.median(baseline[:, 1])
    scale = origin - np.median(baseline[:, 0])

    def add(name, values, error, calc_gap=True):
        frac = summarize(values, error) if calc_gap else ("NA", "NA", "NA")
        result.append(
            ",".join([drug, name, *(f"{v:.3f}" for v in values), f"{error:.4f}", *frac])
        )

    def relative(xs, color):
        return np.array(
            [(origin - bar_edges(pixels, x, (660, 1200), color)[0]) / scale for x in xs]
        )

    stim = relative(oranges, ORANGE)
    dose = relative(grays, GRAY)
    error = 4 / scale
    add("MEA_post_stimulation", stim, error, False)
    add("MEA_post_dose", dose, error)
    # Conservative worst one-sided ratio error from the two bar readings.
    ratio_error = np.max((dose + error) / (stim - error) - dose / stim)
    add("MEA_post_dose_over_stimulation", dose / stim, ratio_error, False)

    def patch(name, xs, origin_y, tick_y, tick_value, inward=False):
        units = tick_value / (tick_y - origin_y)
        edge = 1 if inward else 0
        bars = np.array([bar_edges(pixels, x, (110, 610), BLUE)[edge] for x in xs])
        vals = (bars - origin_y) * units
        add(name, vals, 4 * abs(units))

    patch("patch_spontaneous_firing_Hz", firing, zero, top_tick, hi)
    if drug == "memantine":
        # Magnitude of the inward current. The plotted current is negative.
        patch(
            "patch_inward_sodium_magnitude_pA",
            [242, 336, 428],
            167,
            599,
            3500,
            True,
        )
        patch("patch_action_potential_amplitude_mV", [670, 762, 856], 534, 125, 90)
        patch("patch_spontaneous_amplitude_mV", [1506, 1598, 1690], 534, 125, 70)
    return result


def source_image(pdf, page, mode="RGB"):
    with tempfile.TemporaryDirectory() as temp:
        prefix = str(Path(temp) / "fig")
        subprocess.run(
            ["pdfimages", "-f", str(page), "-l", str(page), "-png", str(pdf), prefix],
            check=True,
        )
        with Image.open(prefix + "-000.png") as image:
            return np.array(image.convert(mode))


def validate_donor_bars(pdf):
    """Compare 76 printed numbers with their independent bar-end coordinates."""
    if (
        hashlib.sha256(pdf.read_bytes()).hexdigest()
        != "36d4bfd5934e56c02ae4422adaec8b413452298eff658150e30966a487539080"
    ):
        raise ValueError("Expected the archived PMC13357697.1 PDF")
    with (HERE / "donors.csv").open() as stream:
        table = {row["donor"]: row for row in csv.DictReader(stream)}
    # Each row order is read from the donor labels printed on the original panel.
    panels = [
        (
            6,
            "calcium",
            1389,
            10.16,
            141,
            158,
            49.77,
            "AD_8 AD_10 AD_9 healthy_5 AD_12 AD_11 healthy_1 AD_7 AD_5 AD_6 healthy_6 healthy_4 AD_2 AD_3 healthy_3 healthy_7 healthy_2 AD_1 AD_4",
        ),
        (
            7,
            "ros",
            1510,
            5.93,
            157,
            176,
            55.28,
            "AD_1 AD_2 AD_8 AD_5 AD_9 healthy_6 healthy_1 healthy_5 AD_10 healthy_7 healthy_4 healthy_2 AD_3 AD_12 AD_11 AD_4 AD_7 AD_6 healthy_3",
        ),
    ]
    for page, assay, zero_x, pixels_per_pct, top, bottom, step, donors in panels:
        pixels = source_image(pdf, page, "L")
        for i, donor in enumerate(donors.split()):
            for first_y, time in [(top, "24h"), (bottom, "1h")]:
                value = float(table[donor][f"{assay}_{time}"])
                x, y = round(zero_x + pixels_per_pct * value), round(first_y + i * step)
                # The dark vertical outline must span three rows within four
                # horizontal pixels, allowing for antialiasing and rounded labels.
                if pixels[y - 1 : y + 2, x - 4 : x + 5].max(axis=0).min() > 115:
                    raise ValueError(f"Bar-end mismatch for {donor} {assay} {time}")


def extract(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("Expected the archived PMC11496884.1 PDF")
    result = [
        "drug,readout,control,injury,treated,plot_error_each,gap_closed,gap_plot_min,gap_plot_max"
    ]
    for drug, (page, *coordinates) in FIGURES.items():
        pixels = source_image(pdf, page)
        result.extend(measure_figure(drug, pixels, coordinates))
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--donor-pdf",
        type=Path,
        help="Verify the transcribed donor values against the original figure bars",
    )
    args = parser.parse_args()
    if args.donor_pdf:
        validate_donor_bars(args.donor_pdf)
    (HERE / "electrophysiology.csv").write_text(extract(args.pdf))
