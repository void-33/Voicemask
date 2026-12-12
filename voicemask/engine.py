from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import onnxruntime as ort
import soundfile as sf

from .bundle import Bundle


@dataclass(frozen=True)
class BlockStats:
    p50_ms: float
    p95_ms: float
    max_ms: float
    real_time_factor: float


class Engine:
    def __init__(
        self,
        bundle: Bundle,
        *,
        threads: int = 1,
        provider: str = "CPUExecutionProvider",
        provider_options: Mapping[str, str] | None = None,
        seed: int | None = None,
        allow_spinning: bool | None = None,
        enable_profiling: bool = False,
        profile_file_prefix: str | None = None,
    ) -> None:
        if threads <= 0:
            raise ValueError("threads must be positive")
        available = ort.get_available_providers()
        if provider not in available:
            raise ValueError(f"ONNX Runtime provider {provider!r} is unavailable; available: {available}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if allow_spinning is not None:
            options.add_session_config_entry(
                "session.intra_op.allow_spinning",
                "1" if allow_spinning else "0",
            )
        if enable_profiling:
            options.enable_profiling = True
            if profile_file_prefix is not None:
                options.profile_file_prefix = profile_file_prefix
        self.bundle = bundle
        selected_provider: str | tuple[str, dict[str, str]]
        if provider_options:
            selected_provider = (
                provider,
                {key: str(value) for key, value in provider_options.items()},
            )
        else:
            selected_provider = provider
        providers: list[str | tuple[str, dict[str, str]]] = [selected_provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(
            bundle.model_bytes,
            sess_options=options,
            providers=providers,
        )
        self.provider = provider
        self.session_providers = self.session.get_providers()
        self.inputs = bundle.manifest["inputs"]
        self.states = bundle.manifest["states"]
        self.audio_input = next(
            name for name, spec in self.inputs.items() if spec["role"] == "audio_in"
        )
        self.output_names = [
            bundle.manifest["audio_out"],
            *(state["out"] for state in self.states),
        ]
        session_inputs = {item.name for item in self.session.get_inputs()}
        expected_inputs = set(self.inputs) | {state["in"] for state in self.states}
        missing_inputs = expected_inputs - session_inputs
        if missing_inputs:
            raise ValueError(f"ONNX model is missing declared inputs: {', '.join(sorted(missing_inputs))}")
        session_outputs = {item.name for item in self.session.get_outputs()}
        missing_outputs = set(self.output_names) - session_outputs
        if missing_outputs:
            raise ValueError(f"ONNX model is missing declared outputs: {', '.join(sorted(missing_outputs))}")
        self.rng = np.random.default_rng(seed)
        self.initial_states = {
            state["in"]: bundle.initial_states[state["init"]].copy()
            for state in self.states
        }
        self.reset_count = 0
        self.nonfinite_count = 0
        self.reset()

    def reset(self) -> None:
        self.state_values = {
            name: value.copy() for name, value in self.initial_states.items()
        }
        self.reset_count += 1

    def _shape_input(self, name: str, values: np.ndarray) -> np.ndarray:
        shape = self.inputs[name]["shape"]
        array = np.asarray(values, dtype=np.float32)
        if array.size != math.prod(shape):
            raise ValueError(
                f"Input {name} has {array.size} values; expected {math.prod(shape)} for shape {shape}"
            )
        return np.ascontiguousarray(array.reshape(shape))

    def process(
        self,
        block: np.ndarray,
        *,
        voice_index: int = 0,
        params: Mapping[str, float | np.ndarray] | None = None,
        noise: np.ndarray | None = None,
        fixed_inputs: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        manifest = self.bundle.manifest
        audio = np.asarray(block, dtype=np.float32)
        if audio.size != manifest["block_in"]:
            raise ValueError(
                f"Input block has {audio.size} samples; expected {manifest['block_in']}"
            )
        if not np.isfinite(audio).all():
            raise ValueError("Input block contains NaN or infinity")
        audio = np.clip(audio.reshape(-1), -1.0, 1.0)
        if voice_index < 0 or voice_index >= len(self.bundle.voices["mu"]):
            raise ValueError(f"voice_index {voice_index} is outside the available voice list")

        overrides = fixed_inputs or {}
        values: dict[str, np.ndarray] = {}
        for name, spec in self.inputs.items():
            role = spec["role"]
            if name in overrides:
                value = overrides[name]
            elif role == "audio_in":
                value = audio
            elif role == "gaussian_noise":
                value = (
                    np.asarray(noise, dtype=np.float32)
                    if noise is not None
                    else self.rng.standard_normal(spec["shape"]).astype(np.float32)
                )
            elif role == "voice":
                value = self.bundle.voices[spec["key"]][voice_index]
            else:
                value = (params or {}).get(name, spec["default"])
            values[name] = self._shape_input(name, np.asarray(value))

        feed = dict(values)
        feed.update(self.state_values)
        try:
            result = self.session.run(self.output_names, feed)
        except Exception:
            self.reset()
            raise

        output = np.asarray(result[0], dtype=np.float32)
        new_states = {
            state["in"]: np.asarray(value, dtype=np.float32)
            for state, value in zip(self.states, result[1:], strict=True)
        }
        if not np.isfinite(output).all() or any(
            not np.isfinite(value).all() for value in new_states.values()
        ):
            self.nonfinite_count += 1
            self.reset()
            return np.zeros(manifest["block_out"], dtype=np.float32)
        if output.size != manifest["block_out"]:
            self.reset()
            raise ValueError(
                f"Model returned {output.size} audio samples; expected {manifest['block_out']}"
            )
        self.state_values = new_states
        return output.reshape(-1).copy()

    def warmup(self, blocks: int | None = None) -> None:
        count = self.bundle.manifest["warmup_blocks"] if blocks is None else blocks
        silence = np.zeros(self.bundle.manifest["block_in"], dtype=np.float32)
        for _ in range(count):
            self.process(silence)
        self.reset()


def run_golden_selftest(bundle: Bundle) -> float:
    if "audio" not in bundle.golden or bundle.manifest["audio_out"] not in bundle.golden:
        raise ValueError("golden.npz must contain audio and the declared audio_out arrays")
    engine = Engine(bundle, seed=0)
    audio = np.asarray(bundle.golden["audio"], dtype=np.float32).reshape(-1)
    expected = np.asarray(
        bundle.golden[bundle.manifest["audio_out"]], dtype=np.float32
    ).reshape(-1)
    block_in = bundle.manifest["block_in"]
    block_out = bundle.manifest["block_out"]
    if audio.size % block_in or expected.size != audio.size // block_in * block_out:
        raise ValueError("Golden audio/output lengths do not match the manifest block sizes")
    noise_name = next(
        (name for name, spec in bundle.manifest["inputs"].items() if spec["role"] == "gaussian_noise"),
        None,
    )
    if noise_name is not None:
        if noise_name not in bundle.golden:
            raise ValueError(f"golden.npz is missing gaussian-noise input {noise_name}")
        golden_noise = np.asarray(bundle.golden[noise_name], dtype=np.float32).reshape(-1)
        if golden_noise.size != audio.size:
            raise ValueError("Golden noise length must match golden audio length")
    else:
        golden_noise = None

    params: dict[str, np.ndarray] = {}
    fixed_inputs: dict[str, np.ndarray] = {}
    voice_index = 0
    for name, spec in bundle.manifest["inputs"].items():
        if spec["role"] == "param" and name in bundle.golden:
            params[name] = bundle.golden[name]
        elif spec["role"] == "voice" and name in bundle.golden:
            fixed_inputs[name] = bundle.golden[name]

    outputs = []
    for start in range(0, audio.size, block_in):
        outputs.append(
            engine.process(
                audio[start : start + block_in],
                voice_index=voice_index,
                params=params,
                noise=(
                    golden_noise[start : start + block_in]
                    if golden_noise is not None
                    else None
                ),
                fixed_inputs=fixed_inputs,
            )
        )
    actual = np.concatenate(outputs)
    max_error = float(np.max(np.abs(actual - expected)))
    tolerance = float(bundle.manifest["golden_tolerance"])
    if max_error > tolerance:
        raise AssertionError(
            f"Golden self-test failed: max abs error {max_error:.6g} exceeds {tolerance:.6g}"
        )
    return max_error


def process_wav(
    bundle: Bundle,
    input_path: str | Path,
    output_path: str | Path,
    *,
    voice_index: int = 0,
    threads: int = 1,
) -> None:
    audio, sample_rate = sf.read(input_path, dtype="float32", always_2d=True)
    expected_rate = bundle.manifest["sample_rate_in"]
    if sample_rate != expected_rate:
        raise ValueError(
            f"Input WAV is {sample_rate} Hz; bundle requires {expected_rate} Hz. Resampling is not implicit."
        )
    mono = audio.mean(axis=1, dtype=np.float32)
    engine = Engine(bundle, threads=threads, seed=0)
    engine.warmup()
    block_size = bundle.manifest["block_in"]
    block_count = math.ceil(len(mono) / block_size) if len(mono) else 0
    result = np.empty(block_count * bundle.manifest["block_out"], dtype=np.float32)
    for index in range(block_count):
        start = index * block_size
        block = mono[start : start + block_size]
        if len(block) < block_size:
            block = np.pad(block, (0, block_size - len(block)))
        output = engine.process(block, voice_index=voice_index)
        out_start = index * bundle.manifest["block_out"]
        result[out_start : out_start + len(output)] = output
    result = result[: block_count * bundle.manifest["block_out"]]
    sf.write(output_path, result, bundle.manifest["sample_rate_out"], subtype="PCM_16")


def benchmark(
    bundle: Bundle,
    *,
    threads: list[int],
    iterations: int = 100,
    provider: str = "CPUExecutionProvider",
    allow_spinning: bool | None = None,
) -> list[tuple[int, BlockStats]]:
    if iterations < 2:
        raise ValueError("iterations must be at least 2")
    block_duration_ms = (
        bundle.manifest["block_in"] / bundle.manifest["sample_rate_in"] * 1000.0
    )
    rows = []
    for thread_count in threads:
        engine = Engine(
            bundle,
            threads=thread_count,
            provider=provider,
            seed=0,
            allow_spinning=allow_spinning,
        )
        engine.warmup()
        silence = np.zeros(bundle.manifest["block_in"], dtype=np.float32)
        elapsed: list[float] = []
        for _ in range(iterations):
            started = time.perf_counter_ns()
            engine.process(silence)
            elapsed.append((time.perf_counter_ns() - started) / 1e6)
        values = np.asarray(elapsed, dtype=np.float64)
        p50 = float(np.percentile(values, 50))
        p95 = float(np.percentile(values, 95))
        maximum = float(np.max(values))
        rows.append(
            (
                thread_count,
                BlockStats(
                    p50_ms=p50,
                    p95_ms=p95,
                    max_ms=maximum,
                    real_time_factor=p95 / block_duration_ms,
                ),
            )
        )
    return rows
