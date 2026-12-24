"""Compare selected US supplement labels to trial formulations, without inferring exposure."""

import argparse
import json
import time
from pathlib import Path

from registry import HERE, check, save_csv, session

LABELS = {
    240737: ("Vitamin E",),
    276041: ("Algal Oil", "Docosahexaenoic Acid", "Eicosapentaenoic Acid"),
    283163: ("Docosahexaenoic Acid", "Eicosapentaenoic Acid"),
    310462: ("Benfotiamine",),
    315591: ("Benfotiamine",),
    322102: ("Nicotinamide",),
    327282: ("Pro-Longevity Factors Blend", "Trans-Resveratrol", "Quercetin"),
    330070: ("Resveratrol",),
    332406: ("Alpha Lipoic Acid",),
    332793: ("Vitamin K1",),
}


def walk(rows, parent=()):
    for r in rows:
        yield parent, r
        yield from walk(r["nestedRows"], (*parent, r["name"]))


def project(label, key):
    check(label["id"] == key and label["offMarket"] == 0, "Review listing status")
    (serving,) = label["servingSizes"]
    n = serving["minQuantity"]
    check(n == serving["maxQuantity"] and n > 0, "Variable serving")
    nodes = list(walk(label["ingredientRows"]))
    for name in LABELS[key]:
        matches = [(path, r) for path, r in nodes if r["name"] == name]
        check(len(matches) == 1, f"Missing or ambiguous ingredient {name}")
        path, r = matches[0]
        (q,) = r["quantity"]
        check(
            q["operator"] == "="
            and q["quantity"] > 0
            and q["unit"] in {"mg", "mcg"}
            and q["servingSizeQuantity"] == n
            and q["servingSizeUnit"] == serving["unit"]
            and q["servingSizeOrder"] == serving["order"],
            "Check declared units",
        )
        yield {
            "dsld": key,
            "entered": label["entryDate"],
            "ingredient": name,
            "form": "|".join(a["name"] for a in r["forms"]),
            "component_of": " > ".join(path),
            "units_per_serving": n,
            "dosage_unit": serving["unit"],
            "amount_per_serving": q["quantity"],
            "unit": q["unit"],
            "link": f"https://dsld.od.nih.gov/label/{key}",
        }


def run(cache, folder, download=False):
    s = session() if download else None
    rows = []
    for key in LABELS:
        file = cache / f"{key}.json"
        if not file.exists() and download:
            cache.mkdir(exist_ok=True, parents=True)
            resp = s.get(
                f"https://api.ods.od.nih.gov/dsld/v9/label/{key}", timeout=(15, 45)
            )
            resp.raise_for_status()
            check(resp.json()["id"] == key, "Wrong label")
            file.write_bytes(resp.content)
            time.sleep(0.3)
        rows.extend(project(json.loads(file.read_bytes()), key))
    save_csv(folder / "supplements.csv", rows)
    print(
        len(LABELS), "supplement labels,", len(rows), "selected ingredient declarations"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=HERE / "extension")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    run(a.cache, a.tables, a.download)
