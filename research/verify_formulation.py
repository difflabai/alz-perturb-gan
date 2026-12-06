"""Check complete treatment fits, their ALZ architecture, saved prior and training receipts."""

import argparse
import ast
import hashlib
import json
from importlib.metadata import version
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import torch

RESEARCH = Path(__file__).resolve().parent
FORMULATION_SHA256 = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


# Shared training code from difflabai/alz-perturb-gan, excluding unrelated score helpers.
ALZ_TRAINING_SHA256 = "3fe0d9ae7bc14cd5562267a3402f0580bef63e5e8e6f50407b95a863bf38be8d"
TRAINING_ADAPTER = RESEARCH.parent / "paper_watch/alztest/harness.py"


def verify_training_adapter(path):
    source = path.read_text()
    (model,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "ConditionalPGAN"
    ]
    # Include the architecture constants, both networks, settings, RNG and trainer.
    lines = source.splitlines(keepends=True)[: model.end_lineno]
    start = next(i for i, line in enumerate(lines) if line.startswith("HIDDEN ="))
    core = "".join(lines[start:]).encode()
    if hashlib.sha256(core).hexdigest() != ALZ_TRAINING_SHA256:
        raise ValueError(
            "training adapter differs from the reference ALZ implementation"
        )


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


def check_state(weight, spec):
    state = torch.load(weight, map_location="cpu", weights_only=True)
    generator, critic, prior = (
        state[name] for name in ("generator", "critic", "prior")
    )
    if set(state) != {"generator", "critic", "prior"}:
        raise ValueError(f"Unexpected checkpoint modules in {weight}")
    labels = generator["cond"].numel()
    outputs = generator["net.4.bias"].numel()
    latent = spec["settings"]["z_dim"]
    if min(labels, outputs) < 1:
        raise ValueError(f"Missing condition or outcome dimension in {weight}")
    for network, inputs, targets in [
        (generator, labels + latent, outputs),
        (critic, labels + outputs, 1),
    ]:
        shapes = {
            "cond": (labels,),
            "net.0.weight": (96, inputs),
            "net.0.bias": (96,),
            "net.2.weight": (96, 96),
            "net.2.bias": (96,),
            "net.4.weight": (targets, 96),
            "net.4.bias": (targets,),
        }
        if set(network) != set(shapes) or any(
            tuple(network[key].shape) != dim for key, dim in shapes.items()
        ):
            raise ValueError(f"Network differs from the ALZ architecture in {weight}")
    if tuple(prior["base.z"].shape) != (spec["settings"]["num_particles"], latent):
        raise ValueError(f"Particle bank differs from the ALZ dimensions in {weight}")
    variant = weight.stem.rsplit("-", 1)[0]
    extra = prior["manipulators.0._extra_state"]
    if (
        extra["class"] != "particlegan.priors.NormalNoiseManipulator"
        or extra["config"]["sigma"] != spec["variants"][variant]["prior_sigma"]
    ):
        raise ValueError(f"Unexpected training prior in {weight}")
    for module in state.values():
        if any(
            not torch.isfinite(value).all()
            for value in module.values()
            if isinstance(value, torch.Tensor)
        ):
            raise ValueError(f"Nonfinite checkpoint tensor in {weight}")


def checkpoint_inventory(research, spec):
    groups = (research / "fit_groups.txt").read_text().splitlines()
    if not groups or len(groups) != len(set(groups)):
        raise ValueError("Expected a nonempty list of distinct treatment fit groups")
    expected = {
        research / group / f"{variant}-{seed}.pt"
        for group in groups
        for variant in spec["variants"]
        for seed in spec["seeds"]
    }
    weights = set(research.glob("**/fits/**/*.pt"))
    receipts = {
        f.with_suffix(".pt")
        for f in research.glob("**/fits/**/*.json")
        if f.stem.startswith(tuple(arm + "-" for arm in spec["variants"]))
    }
    for kind, present in [("weights", weights), ("receipts", receipts)]:
        if present != expected:
            raise ValueError(
                f"Treatment {kind} differ from the registered fit groups: {sorted(expected ^ present)}"
            )
    return sorted(expected)


def verify(*, check_pypi=False):
    verify_training_adapter(TRAINING_ADAPTER)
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
        wheel = next(
            (
                file
                for file in package["urls"]
                if file["packagetype"] == "bdist_wheel"
                and file["digests"]["sha256"] == spec["wheel_sha256"]
            ),
            None,
        )
        if wheel is None:
            raise ValueError("Reference wheel hash differs from the published release")
        with urlopen(wheel["url"], timeout=30) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != spec["wheel_sha256"]:
            raise ValueError(
                "Downloaded ParticleGAN wheel differs from the ALZ reference"
            )
        package_root = Path(find_spec("particlegan").origin).parent
        with ZipFile(BytesIO(payload)) as archive:
            published = {
                name
                for name in archive.namelist()
                if name.startswith("particlegan/") and name.endswith(".py")
            }
            local = {
                f"particlegan/{file.relative_to(package_root).as_posix()}"
                for file in package_root.rglob("*.py")
            }
            if not published or published != local:
                raise ValueError(
                    "Installed ParticleGAN source inventory differs from the wheel"
                )
            for name in sorted(published):
                if (
                    package_root / name.removeprefix("particlegan/")
                ).read_bytes() != archive.read(name):
                    raise ValueError(
                        f"Installed ParticleGAN differs from the published wheel at {name}"
                    )
    weights = checkpoint_inventory(RESEARCH, spec)
    for weight in weights:
        check_receipt(weight, spec)
        check_state(weight, spec)
    return len(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-pypi",
        action="store_true",
        help="verify the current PyPI release, wheel hash and installed package sources",
    )
    print(
        f"Verified {verify(check_pypi=parser.parse_args().check_pypi)} treatment checkpoints"
    )
