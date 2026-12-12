from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from voicemask.bundle import Bundle
from voicemask.engine import Engine


ROOT = Path(__file__).resolve().parents[1]


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _quantize_model(model_bytes: bytes) -> tuple[bytes, dict[str, int]]:
    source = onnx.load_model_from_string(model_bytes)
    source_counts: dict[str, int] = {}
    for node in source.graph.node:
        source_counts[node.op_type] = source_counts.get(node.op_type, 0) + 1
    if source_counts.get("MatMul", 0) == 0:
        raise ValueError("ONNX graph contains no MatMul nodes to quantize")

    with tempfile.TemporaryDirectory(prefix="voicemask-quant-") as directory:
        input_path = Path(directory) / "model.onnx"
        output_path = Path(directory) / "model.int8.onnx"
        input_path.write_bytes(model_bytes)
        quantize_dynamic(
            str(input_path),
            str(output_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
        )
        quantized_bytes = output_path.read_bytes()

    quantized = onnx.load_model_from_string(quantized_bytes)
    onnx.checker.check_model(quantized)
    quantized_counts: dict[str, int] = {}
    for node in quantized.graph.node:
        quantized_counts[node.op_type] = quantized_counts.get(node.op_type, 0) + 1
    return quantized_bytes, {
        "source_matmul": source_counts["MatMul"],
        "dynamic_quantize_matmul": quantized_counts.get("DynamicQuantizeMatMul", 0),
        "matmul_integer": quantized_counts.get("MatMulInteger", 0),
        "remaining_matmul": quantized_counts.get("MatMul", 0),
    }


def _bundle_with_quantized_golden(
    source_path: Path,
    output_path: Path,
) -> tuple[Bundle, dict[str, int]]:
    original = Bundle.load(source_path)
    model_bytes, counts = _quantize_model(original.model_bytes)
    manifest = dict(original.manifest)
    manifest["name"] = f"{manifest['name']} (TEST-ONLY MatMul int8)"
    manifest["sha256"] = hashlib.sha256(model_bytes).hexdigest()

    quantized_without_golden = replace(
        original,
        path=output_path,
        manifest=manifest,
        model_bytes=model_bytes,
    )
    engine = Engine(quantized_without_golden, seed=0)
    audio = np.asarray(original.golden["audio"], dtype=np.float32).reshape(-1)
    block_size = manifest["block_in"]
    noise_name = next(
        (
            name
            for name, spec in manifest["inputs"].items()
            if spec["role"] == "gaussian_noise"
        ),
        None,
    )
    noise = (
        np.asarray(original.golden[noise_name], dtype=np.float32).reshape(-1)
        if noise_name is not None
        else None
    )
    fixed_inputs = {
        name: np.asarray(original.golden[name], dtype=np.float32)
        for name, spec in manifest["inputs"].items()
        if spec["role"] == "voice" and name in original.golden
    }
    params = {
        name: np.asarray(original.golden[name], dtype=np.float32)
        for name, spec in manifest["inputs"].items()
        if spec["role"] == "param" and name in original.golden
    }
    outputs = []
    for start in range(0, audio.size, block_size):
        outputs.append(
            engine.process(
                audio[start : start + block_size],
                noise=(
                    noise[start : start + block_size]
                    if noise is not None
                    else None
                ),
                fixed_inputs=fixed_inputs,
                params=params,
            )
        )
    golden = {name: value.copy() for name, value in original.golden.items()}
    golden[manifest["audio_out"]] = np.concatenate(outputs)
    final_bundle = replace(
        quantized_without_golden,
        golden=golden,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=1))
        archive.writestr("model.onnx", model_bytes)
        archive.writestr(
            "init_states.npz",
            _npz_bytes(original.initial_states),
        )
        archive.writestr("voices.npz", _npz_bytes(original.voices))
        archive.writestr("golden.npz", _npz_bytes(golden))
    return Bundle.load(output_path), counts


def _compare_outputs(
    reference: Bundle,
    quantized: Bundle,
    *,
    blocks: int,
    seed: int,
) -> dict[str, float | int]:
    reference_engine = Engine(reference, threads=8, seed=seed)
    quantized_engine = Engine(quantized, threads=8, seed=seed)
    sample_rate = reference.manifest["sample_rate_in"]
    block_size = reference.manifest["block_in"]
    rng = np.random.default_rng(seed)
    seen = 0
    reference_audio: list[np.ndarray] = []
    quantized_audio: list[np.ndarray] = []
    for index in range(blocks):
        sample_indices = np.arange(block_size, dtype=np.float32) + index * block_size
        seconds = sample_indices / sample_rate
        audio = (
            0.18 * np.sin(2 * np.pi * 140.0 * seconds)
            + 0.04 * np.sin(2 * np.pi * 231.0 * seconds)
        ).astype(np.float32)
        noise = rng.standard_normal(block_size).astype(np.float32)
        reference_audio.append(reference_engine.process(audio, noise=noise))
        quantized_audio.append(quantized_engine.process(audio, noise=noise))
        seen += block_size
    ref = np.concatenate(reference_audio)
    qnt = np.concatenate(quantized_audio)
    difference = ref - qnt
    ref_power = float(np.sum(ref.astype(np.float64) ** 2))
    error_power = float(np.sum(difference.astype(np.float64) ** 2))
    return {
        "blocks": blocks,
        "samples": seen,
        "max_abs": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "snr_db": float(
            10.0 * np.log10(ref_power / max(error_power, np.finfo(np.float64).tiny))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TEST-ONLY dynamic int8 quantization of ONNX MatMul operators"
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-blocks", type=int, default=250)
    args = parser.parse_args()
    output = args.output or args.bundle.with_name(
        f"{args.bundle.stem}_TEST_ONLY_matmul_int8.vcbundle"
    )
    if args.compare_blocks <= 0:
        parser.error("--compare-blocks must be positive")

    quantized, counts = _bundle_with_quantized_golden(args.bundle, output)
    numerical = _compare_outputs(
        Bundle.load(args.bundle),
        quantized,
        blocks=args.compare_blocks,
        seed=7,
    )
    print(f"TEST-ONLY quantized bundle: {output}")
    print(f"Quantized operators: {counts}")
    print(
        "Numerical comparison vs FP32 streaming output: "
        f"max_abs={numerical['max_abs']:.6g}, "
        f"RMSE={numerical['rmse']:.6g}, "
        f"SNR={numerical['snr_db']:.3f} dB "
        f"over {numerical['samples']} samples"
    )
    print(
        "Quantized bundle golden test uses its own quantized expected output; "
        "the FP32-vs-int8 delta above is reported separately."
    )


if __name__ == "__main__":
    main()
