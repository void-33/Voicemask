from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "voicemask_reference_code"
NOTEBOOK = ROOT / "realtime-v6_2_lookahead.ipynb"
sys.path.insert(0, str(REFERENCE))


def _notebook_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]


def _extract_checkpoint_config(cells: list[str]) -> dict[str, Any]:
    config_cell = next(
        source
        for source in cells
        if "PITCH_LOOKAHEAD_FRAMES = 3" in source and "RUN_TAG" in source
    )
    inference_cell = next(
        source
        for source in cells
        if "'weights': results['weights']" in source
        and "'arch': 'rt_v6_causal'" in source
    )
    config_match = re.search(
        r"'config': \{k: globals\(\)\[k\] for k in \((.*?)\) if k in globals\(\)\}",
        inference_cell,
        re.DOTALL,
    )
    if config_match is None:
        raise ValueError("Could not locate the inference checkpoint config in the notebook")
    config_keys = re.findall(r"'([A-Z][A-Z0-9_]*)'", config_match.group(1))
    tree = ast.parse(config_cell)
    values: dict[str, Any] = {}

    def assign(statement: ast.Assign) -> None:
        try:
            value = ast.literal_eval(statement.value)
        except (ValueError, TypeError):
            return
        for target in statement.targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
            elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
                for name_node, item in zip(target.elts, value, strict=True):
                    if isinstance(name_node, ast.Name):
                        values[name_node.id] = item

    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            assign(statement)
        elif isinstance(statement, ast.If):
            test = ast.dump(statement.test, include_attributes=False)
            if "RUN_MODE" not in test or "'quick'" not in test and '"quick"' not in test:
                continue

    config = {key: values[key] for key in config_keys if key in values}
    missing = set(config_keys) - config.keys() - {
        "LOGF0_REF",
        "LOGF0_SCALE",
        "PITCH_SPLIT",
    }
    if missing:
        raise ValueError(
            f"Notebook config values are not literal defaults: {', '.join(sorted(missing))}"
        )
    if "LOGF0_REF, LOGF0_SCALE = float(spk_f0_mu.mean()), 0.5" not in "\n".join(cells):
        raise ValueError("Notebook speaker-pitch reference formula changed")
    if "PITCH_SPLIT = (c_lo + c_hi) / 2" not in "\n".join(cells):
        raise ValueError("Notebook pitch-group split formula changed")
    return config


def _make_checkpoint(output: Path, variant: str) -> None:
    if not (REFERENCE / "nbmodel.py").exists():
        subprocess.run(
            [sys.executable, str(REFERENCE / "extract_nbmodel.py"), str(NOTEBOOK)],
            cwd=REFERENCE,
            check=True,
        )
    import nbmodel

    torch.manual_seed(42)
    np.random.seed(42)
    config = _extract_checkpoint_config(_notebook_cells())
    if variant == "v6":
        config.pop("PITCH_LOOKAHEAD_FRAMES")
        config.pop("VOC_LOOKAHEAD_FRAMES")
    f0_mu = torch.cat(
        (
            torch.linspace(np.log(100.0), np.log(160.0), 20),
            torch.linspace(np.log(200.0), np.log(300.0), 20),
        )
    ).float()
    groups = torch.cat((torch.zeros(20), torch.ones(20))).long()
    low_mean = f0_mu[groups == 0].mean().item()
    high_mean = f0_mu[groups == 1].mean().item()
    config["PITCH_SPLIT"] = (low_mean + high_mean) / 2
    config["LOGF0_REF"] = float(f0_mu.mean())
    config["LOGF0_SCALE"] = 0.5

    for name in (
        "LOOKAHEAD_FRAMES",
        "F0_MIN",
        "F0_MAX",
        "YIN_THRESHOLD",
        "F0_PRIOR_HZ",
        "F0_PRIOR_SD",
        "STAT_DECAY",
        "STAT_N0_MEAN",
        "STAT_N0_VAR",
        "EN_DECAY_DB",
        "EN_INIT_DB",
        "RMS_PEAK_DECAY",
    ):
        setattr(nbmodel, name, config[name])
    nbmodel.PITCH_LOOKAHEAD_FRAMES = config.get("PITCH_LOOKAHEAD_FRAMES", 0)
    nbmodel.VOC_LOOKAHEAD_FRAMES = config.get("VOC_LOOKAHEAD_FRAMES", 0)
    if config["LOOKAHEAD_FRAMES"] != 4:
        raise ValueError("Notebook no longer contains the expected encoder lookahead")
    if variant == "v6.2" and (
        config["PITCH_LOOKAHEAD_FRAMES"] != 3
        or config["VOC_LOOKAHEAD_FRAMES"] != 2
    ):
        raise ValueError("Notebook no longer contains the required v6.2 lookahead values")
    if variant == "v6" and (nbmodel.PITCH_LOOKAHEAD_FRAMES or nbmodel.VOC_LOOKAHEAD_FRAMES):
        raise ValueError("The v6 reference checkpoint must omit pitch/vocoder lookahead")

    encoder = nbmodel.ContentEncoder(
        config["CONTENT_EMBED_DIM"],
        config["LOOKAHEAD_FRAMES"],
        config["N_ATTN_LAYERS"],
        config["N_ATTN_HEADS"],
        config["N_PSEUDO_CLASSES"],
        conv_kernel=(
            config["CONV_MODULE_KERNEL"] if config["USE_CONV_MODULE"] else 0
        ),
    )
    adapter = nbmodel.FiLMAdapter(
        config["SPEAKER_EMBED_DIM"],
        config["CONTENT_EMBED_DIM"],
        config["NORM_DECAY"],
        config["NORM_N0"],
    )
    decoder = nbmodel.HiFiGANGenerator(
        dim=config["CONTENT_EMBED_DIM"],
        spk_dim=config["SPEAKER_EMBED_DIM"],
        rates=(8, 5, 4, 2),
        ch0=config["GEN_CHANNELS"],
        kernels=tuple(config["MRF_KERNELS"]),
        n_harm=config["N_HARMONICS"],
        mrf_blocks_per_kernel=2,
    )
    content_head2 = torch.nn.Linear(
        config["CONTENT_EMBED_DIM"], config["N_PSEUDO_FINE"]
    )

    generator = torch.Generator().manual_seed(42)
    embeddings = torch.randn(
        (len(f0_mu), config["SPEAKER_EMBED_DIM"]), generator=generator
    )
    embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    speakers = [f"TEST_ONLY_speaker_{index:02d}" for index in range(len(f0_mu))]
    checkpoint = {
        "content_enc": encoder.state_dict(),
        "adapter": adapter.state_dict(),
        "decoder": decoder.state_dict(),
        "arch": "rt_v6_causal",
        "causal": True,
        "weights": {},
        "step": 0,
        "config": config,
        "content_head2": content_head2.state_dict(),
        "pseudo_phone_centroids": None,
        "pseudo_phone_centroids_fine": None,
        "heldout_speakers": [],
        "train_speakers": speakers,
        "train_speaker_mean_embeddings": embeddings,
        "train_speaker_f0_mu": f0_mu,
        "train_speaker_f0_sd": torch.full_like(f0_mu, config["F0_PRIOR_SD"]),
        "train_speaker_pitch_group": groups,
        "eval": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    parameters = sum(
        tensor.numel()
        for group in ("content_enc", "adapter", "decoder")
        for tensor in checkpoint[group].values()
    )
    print(
        f"Wrote TEST-ONLY random-weight {variant} checkpoint {output} "
        f"({parameters:,} model parameters; not a usable anonymization model)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v6", "v6.2"), default="v6.2")
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "test-artifacts" / f"TEST_ONLY_random_{args.variant}_weights.pt"
    _make_checkpoint(output.expanduser().resolve(), args.variant)


if __name__ == "__main__":
    main()
