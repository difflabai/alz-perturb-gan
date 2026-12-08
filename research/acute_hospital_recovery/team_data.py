"""Read the two hash-pinned files released with the TEAM economic analysis."""

import hashlib
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
FILES = {
    "team.xlsx": (
        "TEAM economic evaluation dataset.xlsx",
        "6d4d544bdc9e8d528354934cb5948334bdc578307becba946147391ed873f6ec",
    ),
    "guide.pdf": (
        "README_for_TEAM economic evaluation dataset.pdf",
        "85221df369c8eb6506659dbe10e6f9cbb98797fe59f6a84291f30bb8357ba51e",
    ),
}
FEATURES = ["age", "pi_trans_b", "admission_mmse", "mmse_gain"]
ARMS = ("usual", "specialist")


def fetch(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for local, (remote, expected) in FILES.items():
        path = cache / local
        if path.exists():
            content = path.read_bytes()
        else:
            url = (
                f"https://zenodo.org/api/records/4996784/files/{quote(remote)}/content"
            )
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            content = response.content
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Release checksum mismatch for {local}")
        if not path.exists():
            path.write_bytes(content)
    return cache / "team.xlsx"


def load(cache):
    path = fetch(cache)
    sheets = pd.read_excel(
        path, sheet_name=["clinical data", "intervention"], na_values="."
    )
    d = (
        sheets["clinical data"]
        .set_index("study_number", verify_integrity=True)
        .sort_index()
    )
    assignment = sheets["intervention"].set_index("patient ID", verify_integrity=True)
    code = "wardtype (0=MMHU, 1=geriatric, 2=general ward)"
    pd.testing.assert_series_equal(
        d.wardtype, assignment[code].sort_index(), check_names=False
    )
    assert d.wardtype.value_counts().to_dict() == {0: 309, 1: 204, 2: 86}
    assert set(d.po_status) == {"A", "D"} and d.pi_residencecode.isin([0, 1]).all()
    for prefix, output in [("pi", "admission_mmse"), ("po", "followup_sum")]:
        items = d[[f"{prefix}_mmse{i}" for i in range(1, 12)]]
        for (_, item), maximum in zip(
            items.items(), [5, 5, 3, 5, 3, 2, 1, 3, 1, 1, 1], strict=True
        ):
            assert item.dropna().isin(range(maximum + 1)).all()
        d[output] = items.sum(axis=1, min_count=11)
    assert d.po_mmse_total.dropna().isin(range(31)).all()
    for key in ["pi_trans_b", "po_trans_b", "pi_mob_b", "po_mob_b"]:
        assert d[key].dropna().isin(range(4)).all()
    d["arm"] = np.where(d.wardtype == 0, "specialist", "usual")
    d["alive"] = d.po_status.eq("A")
    # The workbook fills follow-up totals with zero after death.
    assert d.loc[~d.alive, "po_mmse_total"].eq(0).all()
    assert d.loc[~d.alive, "followup_sum"].isna().all()
    d["mmse_gain"] = (d.po_mmse_total - d.admission_mmse).where(d.alive)
    return d


def eligible(d, arm):
    return d.loc[d.arm.eq(arm) & d.alive].dropna(subset=FEATURES)


def table(frame, name, write):
    path = HERE / name
    content = frame.to_csv(index=False, float_format="%.17g")
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Generated result differs from {name}")
