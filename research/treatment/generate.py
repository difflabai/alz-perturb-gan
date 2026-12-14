"""Run a small, matched CellGemma panel. Cache each complete batch separately."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
SEEDS = (61, 127, 293)
CAP = 320
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def snapshot():
    return Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "decoders/tahoe/*.json",
                "model-*.safetensors",
                "decoders/tahoe/model.safetensors",
            ],
        )
    )


def ranked(profile):
    return " ".join(
        profile[profile > 0].sort_values(ascending=False, kind="stable").index[:1000]
    )


def batches(folder, model_dir, panel=None, seeds=SEEDS, cap=CAP):
    shift = pd.Series(
        json.loads((model_dir / "decoders/tahoe/mean_delta_global.json").read_text())
    )
    profiles = pd.read_csv(
        (folder if (folder / "profiles.csv.gz").exists() else folder.parent)
        / "profiles.csv.gz",
        index_col="gene",
        float_precision="round_trip",
    )
    profiles = profiles.loc[profiles.index.intersection(shift.index)]
    if panel is None:
        panel = json.loads((folder / "panel.json").read_text())
    drugs = [
        (r["name"] + "@" + r["um"], r["name"], r["smiles"], r["um"]) for r in panel
    ]
    drugs.extend([(f"blank{i}", "none", "", "0") for i in (1, 2)])
    for j, col in enumerate(c for c in profiles if c != "PsychAD"):
        ctrl = profiles[col]
        baseline = (ctrl + shift.loc[ctrl.index]).clip(lower=0)
        src, mean = ranked(ctrl), ranked(baseline)
        for i, seed in enumerate(seeds):
            offset = (j + 3 * i) % len(drugs)
            rows = drugs[offset:] + drugs[:offset]
            prompts = [
                f"<bos><|turn>user\n{PREAMBLE}\n\nDrug name: {name}\nDrug SMILES: {smiles}\nConcentration: {um} uM\n\nSource: {src}\n\nMean Global prediction: {mean}\nTarget: <turn|>\n<|turn>model\n"
                for _, name, smiles, um in rows
            ]
            config = {
                "model": MODEL,
                "revision": REVISION,
                "profile": col,
                "seed": seed,
                "precision": "bfloat16",
                "cap": cap,
                "temperature": 0.7,
                "keys": [r[0] for r in rows],
                "prompt_sha256": hashlib.sha256(
                    json.dumps(prompts).encode()
                ).hexdigest(),
            }
            yield f"{col}-{seed}.json", config, prompts, baseline


def run(folders, device, generate_batches=batches):
    model_dir = snapshot()
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = None
    stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    for folder in folders:
        out = folder / "draws"
        out.mkdir(exist_ok=True)
        for name, cfg, prompts, _ in generate_batches(folder, model_dir):
            path = out / name
            if path.exists():
                saved = json.loads(path.read_text())
                assert saved["config"] == cfg and len(saved["rows"]) == len(prompts)
                continue
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    model_dir, device_map={"": device}, dtype=torch.bfloat16
                ).eval()
            x = tok(
                prompts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to(device)
            torch.manual_seed(cfg["seed"])
            with torch.inference_mode():
                seq = model.generate(
                    **x,
                    do_sample=True,
                    temperature=cfg["temperature"],
                    max_new_tokens=cfg["cap"],
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=stops,
                )
            results = []
            for ids in seq[:, x.input_ids.shape[1] :].tolist():
                finish = next((k for k, t in enumerate(ids) if t in stops), len(ids))
                results.append(
                    {
                        "text": tok.decode(ids[:finish], skip_special_tokens=True),
                        "tokens": finish,
                        "truncated": finish == cfg["cap"],
                    }
                )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"config": cfg, "rows": results}, indent=2) + "\n"
            )
            tmp.replace(path)
            print(folder, name, [v["tokens"] for v in results], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("folders", type=Path, nargs="*", default=[HERE])
    a = p.parse_args()
    run(a.folders, a.device)
