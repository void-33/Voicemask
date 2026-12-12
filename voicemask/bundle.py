from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_REQUIRED_FILES = {
    "manifest.json",
    "model.onnx",
    "init_states.npz",
    "voices.npz",
    "golden.npz",
}
_INPUT_ROLES = {"audio_in", "gaussian_noise", "voice", "param"}
_REQUIRED_VOICE_KEYS = {"emb", "mu", "sd", "group"}


def _read_npz(data: bytes, filename: str) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}
    except (ValueError, OSError) as exc:
        raise ValueError(f"Invalid {filename}: {exc}") from exc


def _positive_shape(shape: Any, label: str) -> list[int]:
    if not isinstance(shape, list) or not shape:
        raise ValueError(f"{label} must be a non-empty list of static dimensions")
    if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in shape):
        raise ValueError(f"{label} must contain only positive static dimensions")
    return shape


@dataclass(frozen=True)
class Bundle:
    path: Path
    manifest: dict[str, Any]
    model_bytes: bytes
    initial_states: dict[str, np.ndarray]
    voices: dict[str, np.ndarray]
    golden: dict[str, np.ndarray]

    @classmethod
    def load(cls, path: str | Path) -> "Bundle":
        bundle_path = Path(path)
        try:
            archive = zipfile.ZipFile(bundle_path)
        except (OSError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Cannot open bundle {bundle_path}: {exc}") from exc

        with archive:
            entries = {item.filename: item for item in archive.infolist()}
            missing = _REQUIRED_FILES - entries.keys()
            if missing:
                raise ValueError(f"Bundle is missing required files: {', '.join(sorted(missing))}")
            compressed = [
                name
                for name in _REQUIRED_FILES
                if entries[name].compress_type != zipfile.ZIP_STORED
            ]
            if compressed:
                raise ValueError(f"Bundle files must be uncompressed: {', '.join(sorted(compressed))}")
            try:
                manifest = json.loads(archive.read("manifest.json"))
                model_bytes = archive.read("model.onnx")
                states = _read_npz(archive.read("init_states.npz"), "init_states.npz")
                voices = _read_npz(archive.read("voices.npz"), "voices.npz")
                golden = _read_npz(archive.read("golden.npz"), "golden.npz")
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid bundle contents: {exc}") from exc

        cls._validate(manifest, model_bytes, states, voices)
        expected_hash = manifest["sha256"].lower()
        actual_hash = hashlib.sha256(model_bytes).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"model.onnx sha256 mismatch: expected {expected_hash}, got {actual_hash}"
            )
        return cls(bundle_path, manifest, model_bytes, states, voices, golden)

    @staticmethod
    def _validate(
        manifest: dict[str, Any],
        model_bytes: bytes,
        states: dict[str, np.ndarray],
        voices: dict[str, np.ndarray],
    ) -> None:
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain a JSON object")
        if manifest.get("bundle_version") != 1:
            raise ValueError(
                f"Unsupported bundle_version {manifest.get('bundle_version')!r}; supported version is 1"
            )
        for field in ("name", "arch", "model", "sha256", "audio_out"):
            if not isinstance(manifest.get(field), str) or not manifest[field]:
                raise ValueError(f"manifest.{field} must be a non-empty string")
        if manifest["model"] != "model.onnx":
            raise ValueError("manifest.model must refer to model.onnx")
        if len(manifest["sha256"]) != 64:
            raise ValueError("manifest.sha256 must be a SHA-256 hex digest")
        try:
            int(manifest["sha256"], 16)
        except ValueError as exc:
            raise ValueError("manifest.sha256 must be a SHA-256 hex digest") from exc
        if not model_bytes:
            raise ValueError("model.onnx is empty")

        for field in ("sample_rate_in", "sample_rate_out", "block_in", "block_out"):
            value = manifest.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"manifest.{field} must be a positive integer")
        for field in ("algorithmic_delay_samples", "warmup_blocks"):
            value = manifest.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"manifest.{field} must be a non-negative integer")
        tolerance = manifest.get("golden_tolerance")
        if not isinstance(tolerance, (int, float)) or tolerance <= 0:
            raise ValueError("manifest.golden_tolerance must be positive")

        inputs = manifest.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError("manifest.inputs must be a non-empty object")
        audio_inputs = 0
        for name, spec in inputs.items():
            if not isinstance(name, str) or not isinstance(spec, dict):
                raise ValueError("manifest.inputs must map input names to objects")
            _positive_shape(spec.get("shape"), f"input {name} shape")
            role = spec.get("role")
            if role not in _INPUT_ROLES:
                raise ValueError(f"Unknown input role {role!r} for {name}")
            audio_inputs += role == "audio_in"
            if role == "voice" and not isinstance(spec.get("key"), str):
                raise ValueError(f"Voice input {name} must name a voices.npz key")
            if role == "param" and "default" not in spec:
                raise ValueError(f"Param input {name} must define a default")
        if audio_inputs != 1:
            raise ValueError("manifest.inputs must contain exactly one audio_in role")

        state_specs = manifest.get("states")
        if not isinstance(state_specs, list):
            raise ValueError("manifest.states must be a list")
        state_inputs: set[str] = set()
        state_outputs: set[str] = set()
        state_inits: set[str] = set()
        for state in state_specs:
            if not isinstance(state, dict) or not all(
                isinstance(state.get(key), str) and state[key]
                for key in ("in", "out", "init")
            ):
                raise ValueError("Each manifest state needs non-empty in, out, and init names")
            if state["in"] in state_inputs or state["out"] in state_outputs:
                raise ValueError("Manifest state input/output names must be unique")
            if state["init"] in state_inits:
                raise ValueError("Manifest state initialization keys must be unique")
            state_inputs.add(state["in"])
            state_outputs.add(state["out"])
            state_inits.add(state["init"])
        missing_states = state_inits - states.keys()
        if missing_states:
            raise ValueError(f"Initial state arrays are missing: {', '.join(sorted(missing_states))}")
        unused_states = states.keys() - state_inits
        if unused_states:
            raise ValueError(f"Initial state arrays are not declared: {', '.join(sorted(unused_states))}")

        missing_voice_keys = _REQUIRED_VOICE_KEYS - voices.keys()
        if missing_voice_keys:
            raise ValueError(f"voices.npz is missing keys: {', '.join(sorted(missing_voice_keys))}")
        count = voices["emb"].shape[0] if voices["emb"].ndim == 2 else 0
        if count == 0:
            raise ValueError("voices.npz emb must have shape [N, D] with N > 0")
        if any(voices[key].ndim != 1 or len(voices[key]) != count for key in ("mu", "sd", "group")):
            raise ValueError("voices.npz mu, sd, and group must each have shape [N]")
        if not all(np.issubdtype(voices[key].dtype, np.number) for key in voices):
            raise ValueError("voices.npz arrays must have numeric dtypes")

        for name, spec in inputs.items():
            if spec["role"] == "voice" and spec["key"] not in voices:
                raise ValueError(f"Voice input {name} refers to missing voices key {spec['key']!r}")
