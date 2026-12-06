"""Check active treatment checkpoint receipts against the ALZ reference."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

RESEARCH = Path(__file__).resolve().parent
FORMULATION_SHA256 = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


def check_receipt(weight, spec):
    record = json.loads(weight.with_suffix(".json").read_text())
    settings = record.get("training", record.get("context", record))
    arm, seed = weight.stem.rsplit("-", 1)
    options = spec["variants"][arm]
    if (
        int(seed) not in spec["seeds"]
        or int(seed) != settings["seed"]
        or settings.get("variant", arm) != arm
        or settings["release"] != spec["release"]
        or record.get("updates", settings.get("updates")) != spec["updates"]
    ):
        raise ValueError(
            f"checkpoint release, seed, variant or update mismatch in {weight}"
        )
    # Earlier receipts recorded the recipe and transport constants individually.
    fingerprint = settings.get(
        "formulation_sha256", settings.get("sha256", {}).get("formulation.json")
    )
    if fingerprint is None and "recipe" not in settings:
        raise ValueError(f"missing formulation in {weight}")
    if fingerprint is not None and fingerprint != FORMULATION_SHA256:
        raise ValueError(f"formulation hash mismatch in {weight}")
    if settings.get("recipe", spec["recipe"]) != spec["recipe"]:
        raise ValueError(f"recipe mismatch in {weight}")
    for field, option in [("epsilon", "rhbi_eps"), ("rho", "rhbi_rho")]:
        if (field in settings or fingerprint is None) and settings.get(
            field
        ) != options[option]:
            raise ValueError(f"transport setting {field} differs in {weight}")
    rates = {
        "generator": options["lr"],
        "critic": options["lr"] * options["d_lr_mult"],
        "particles": options["lr"] * options["prior_lr_mult"],
    }
    for observed in (
        settings.get("initial_rates", settings.get("rates")),
        record.get("final_rates", settings.get("final_rates", rates)),
    ):
        if observed != rates:
            raise ValueError(f"optimizer-rate mismatch in {weight}")


def verify(*, check_pypi=False):
    config = (RESEARCH / "patient_outcomes/formulation.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != FORMULATION_SHA256:
        raise ValueError("study formulation differs from the ALZ Unified v17 reference")
    spec = json.loads(config)
    if version("particlegan") != spec["release"]:
        raise ValueError(f"install ParticleGAN {spec['release']} for this study")
    if check_pypi:
        with urlopen("https://pypi.org/pypi/particlegan/json", timeout=20) as response:
            package = json.load(response)
        if package["info"]["version"] != spec["release"]:
            raise ValueError(f"PyPI now lists ParticleGAN {package['info']['version']}")
        if not any(
            f["packagetype"] == "bdist_wheel"
            and f["digests"]["sha256"] == spec["wheel_sha256"]
            for f in package["urls"]
        ):
            raise ValueError("reference wheel hash differs from the published release")
    # A missing weight should not silently remove its metadata from the audit.
    weights = set(RESEARCH.glob("**/fits/**/*.pt"))
    receipts = {
        f.with_suffix(".pt")
        for f in RESEARCH.glob("**/fits/**/*.json")
        if f.stem.startswith(tuple(arm + "-" for arm in spec["variants"]))
    }
    if not weights or weights != receipts:
        raise ValueError(f"weights and receipts differ: {sorted(weights ^ receipts)}")
    for weight in sorted(weights):
        check_receipt(weight, spec)
    return len(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-pypi",
        action="store_true",
        help="also check the current PyPI release and wheel hash",
    )
    print(
        f"Verified {verify(check_pypi=parser.parse_args().check_pypi)} treatment checkpoints"
    )
