from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import PulseAudioBackend
from .bundle import Bundle
from .live import LivePipeline, LiveStats


_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
_ENROLLMENT_KEYS = {"emb", "mu", "sd", "group", "cos_src", "cos_pool", "shift_st"}


class RuntimeController:
    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        threads: int = 8,
        allow_spinning: bool = False,
    ) -> None:
        data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        self.cache_dir = cache_dir or data_home / "voicemask" / "models"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.threads = threads
        self.allow_spinning = allow_spinning
        self.bundle: Bundle | None = None
        self.bundle_hash: str | None = None
        self.pipeline: LivePipeline | None = None
        self.worker: threading.Thread | None = None
        self.enrollment_worker: threading.Thread | None = None
        self.selected_mic = ""
        self.selected_voice = 0
        self.state = "idle"
        self.error = ""
        self.last_stats: LiveStats | None = None
        self.enrollment_status = "not enrolled"
        self.enrollment_profiles: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        self._mic_gain_db = 0.0
        self._gate_threshold_dbfs = -44.0
        self._gate_enabled = True
        self._output_gain_db = 0.0
        self._model_gate = True
        self._muted = True
        self._microphones_cache: list[str] = []
        self._microphones_checked_at = 0.0

    @staticmethod
    def physical_inputs() -> list[str]:
        return [
            source
            for source in PulseAudioBackend.list_inputs()
            if source != "voicemask_mic"
            and not source.endswith(".monitor")
            and "voicemask" not in source.lower()
        ]

    def available_inputs(self) -> list[str]:
        now = time.monotonic()
        if now - self._microphones_checked_at >= 2.0:
            self._microphones_cache = self.physical_inputs()
            self._microphones_checked_at = now
        return list(self._microphones_cache)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def load_model(self, path: Path, *, trust_unsafe_checkpoint: bool = False) -> dict[str, str]:
        self.stop()
        with self._lock:
            self.bundle = None
            self.bundle_hash = None
            self.enrollment_profiles = {}
            self.enrollment_status = "not enrolled"
            self._muted = True
        source = path.expanduser().resolve()
        if source.suffix.lower() == ".pt":
            digest = self._sha256(source)
            bundle_path = self.cache_dir / f"{digest}.vcbundle"
            if not bundle_path.is_file():
                command = [
                    sys.executable,
                    "-m",
                    "exporters.export_checkpoint",
                    str(source),
                    str(bundle_path),
                ]
                if trust_unsafe_checkpoint:
                    command.append("--trust-unsafe-checkpoint")
                try:
                    result = subprocess.run(
                        command,
                        cwd=Path(__file__).resolve().parents[1],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=3600,
                    )
                except subprocess.CalledProcessError as exc:
                    detail = (exc.stderr or exc.stdout).strip()
                    bundle_path.unlink(missing_ok=True)
                    raise RuntimeError(detail or f"Checkpoint export failed with exit code {exc.returncode}") from exc
                except subprocess.TimeoutExpired as exc:
                    bundle_path.unlink(missing_ok=True)
                    raise RuntimeError("Checkpoint export timed out after one hour") from exc
                if result.stdout.strip():
                    print(result.stdout.strip())
            elif trust_unsafe_checkpoint:
                # The content-addressed artifact already exists; no pickle loading is needed.
                pass
        elif source.suffix.lower() == ".vcbundle":
            digest = self._sha256(source)
            bundle_path = self.cache_dir / f"{digest}.vcbundle"
            if source != bundle_path:
                temporary = bundle_path.with_suffix(".tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(bundle_path)
        else:
            raise ValueError("Choose a .pt checkpoint or .vcbundle file")

        bundle = Bundle.load(bundle_path)
        with self._lock:
            self.bundle = bundle
            self.bundle_hash = digest
            self.selected_voice = 0
            self.error = ""
            self.last_stats = None
            self._load_enrollment_profile()
        return {
            "name": str(bundle.manifest["name"]),
            "arch": str(bundle.manifest["arch"]),
            "enrollment": self.enrollment_status,
        }

    def _enrollment_path(self) -> Path:
        if self.bundle_hash is None:
            raise RuntimeError("Load a bundle before enrollment")
        return self.cache_dir / f"{self.bundle_hash}.enrollment.npz"

    def _load_enrollment_profile(self) -> None:
        assert self.bundle is not None
        path = self._enrollment_path()
        self.enrollment_profiles = {}
        if not path.is_file():
            self.enrollment_status = "not enrolled"
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                profile = {key: data[key].copy() for key in data.files}
            if not _ENROLLMENT_KEYS.issubset(profile):
                raise ValueError("enrollment profile is missing required arrays")
            count = len(profile["mu"])
            if count == 0 or any(
                profile[key].shape[0] != count
                for key in ("emb", "sd", "group", "cos_src", "cos_pool", "shift_st")
            ):
                raise ValueError("enrollment profile arrays have inconsistent lengths")
            metadata = self.bundle.manifest.get("voice_meta", {})
            max_source = float(metadata.get("source_cos_max", 0.65))
            max_pool = float(metadata.get("pool_cos_max", 0.9))
            min_shift = float(metadata.get("min_pitch_shift_st", 3.0))
            source_mu = float(profile["source_mu"])
            split = float(metadata.get("pitch_split_logf0", 0.0))
            same_group_required = metadata.get("pitch_policy", "same_gender") == "same_gender"
            source_group = int(source_mu > split)
            if (
                not np.isfinite(profile["emb"]).all()
                or not np.isfinite(profile["mu"]).all()
                or not np.isfinite(profile["sd"]).all()
                or not np.isfinite(profile["cos_src"]).all()
                or not np.isfinite(profile["cos_pool"]).all()
                or not np.isfinite(profile["shift_st"]).all()
                or np.any(profile["cos_src"] >= max_source)
                or np.any(profile["cos_pool"] >= max_pool)
                or np.any(np.abs(profile["shift_st"]) < min_shift)
                or np.any(profile["sd"] <= 0)
                or (
                    same_group_required
                    and np.any(profile["group"] != source_group)
                )
            ):
                raise ValueError("enrollment profile contains a voice that fails notebook rules")
            for key in ("emb", "mu", "sd", "group"):
                self.bundle.voices[key] = profile[key]
            self.enrollment_profiles = profile
            self.enrollment_status = f"enrolled: {count} passing voices"
        except (OSError, ValueError, KeyError) as exc:
            path.unlink(missing_ok=True)
            self.enrollment_status = f"enrollment profile rejected: {exc}"

    def start(self) -> None:
        with self._lock:
            if self.pipeline is not None and self.worker is not None and self.worker.is_alive():
                return
            if self.bundle is None:
                raise RuntimeError("Load a .pt checkpoint or .vcbundle first")
            if not self.selected_mic:
                sources = self.available_inputs()
                if not sources:
                    raise RuntimeError("No physical microphone sources are available")
                self.selected_mic = PulseAudioBackend().default_input()
                if self.selected_mic not in sources:
                    self.selected_mic = sources[0]
            pipeline = LivePipeline(
                self.bundle,
                PulseAudioBackend(),
                input_name=self.selected_mic,
                threads=self.threads,
                allow_spinning=self.allow_spinning,
                voice_index=self.selected_voice,
                gate_threshold_dbfs=self._gate_threshold_dbfs,
                gate_enabled=self._gate_enabled,
                input_gain_db=self._mic_gain_db,
                output_gain_db=self._output_gain_db,
                model_output_gate=self._model_gate,
            )
            pipeline.muted = self._muted or not self.enrollment_status.startswith("enrolled:")
            self.pipeline = pipeline
            self.state = "starting"
            self.error = ""
            self.last_stats = None
            self.worker = threading.Thread(target=self._run_pipeline, args=(pipeline,), name="voicemask-runtime", daemon=True)
            self.worker.start()
        if pipeline.started_event.wait(timeout=10.0):
            with self._lock:
                if self.pipeline is pipeline and self.state == "starting":
                    self.state = "running"

    def _run_pipeline(self, pipeline: LivePipeline) -> None:
        try:
            stats = pipeline.run()
            with self._lock:
                self.last_stats = stats
                if self.state != "stopping":
                    self.state = "stopped"
        except Exception as exc:
            with self._lock:
                if pipeline.stop_event.is_set():
                    self.state = "stopped"
                else:
                    self.error = str(exc)
                    self.state = "error"
        finally:
            with self._lock:
                if self.pipeline is pipeline:
                    self.pipeline = None
                if self.state == "stopping":
                    self.state = "stopped"

    def stop(self) -> None:
        with self._lock:
            pipeline = self.pipeline
            worker = self.worker
            if pipeline is None:
                return
            self.state = "stopping"
            pipeline.stop()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=15.0)
            if worker.is_alive():
                raise RuntimeError("VoiceMask runtime did not stop within 15 seconds")
        with self._lock:
            if self.pipeline is pipeline:
                self.pipeline = None
            if self.state == "stopping":
                self.state = "stopped"

    def select_mic(self, source: str) -> None:
        with self._lock:
            if self.pipeline is not None:
                raise RuntimeError("Stop VoiceMask before changing the microphone")
            if source not in self.available_inputs():
                raise ValueError("Choose an available physical microphone")
            self.selected_mic = source

    def set_voice(self, voice: int) -> None:
        with self._lock:
            if self.pipeline is not None:
                raise RuntimeError("Stop VoiceMask before changing the voice")
            if self.enrollment_status != "not enrolled" and not self.enrollment_status.startswith("enrolled:"):
                raise RuntimeError(self.enrollment_status)
            if self.enrollment_status == "not enrolled":
                raise RuntimeError("Complete voice enrollment before choosing a voice")
            assert self.bundle is not None
            if not 0 <= voice < len(self.bundle.voices["mu"]):
                raise ValueError("Selected voice is outside the passing enrolled voice list")
            self.selected_voice = voice

    def update_controls(self, values: dict[str, object]) -> None:
        allowed = {"gate_threshold_dbfs", "gate_enabled", "model_output_gate", "output_gain_db", "input_gain_db", "muted"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown control setting(s): {', '.join(sorted(unknown))}")
        numeric_ranges = {
            "gate_threshold_dbfs": (-80.0, -6.0),
            "input_gain_db": (-30.0, 24.0),
            "output_gain_db": (-30.0, 12.0),
        }
        for key, limits in numeric_ranges.items():
            if key in values:
                try:
                    value = float(values[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} must be a number") from exc
                if not np.isfinite(value) or not limits[0] <= value <= limits[1]:
                    label = key.replace("_db", "").replace("_", " ")
                    raise ValueError(f"{label.title()} must be between {limits[0]} and {limits[1]} dB")
        pipeline = self.pipeline
        if pipeline is not None:
            pipeline.update_controls(values)
        with self._lock:
            if "gate_threshold_dbfs" in values:
                self._gate_threshold_dbfs = float(values["gate_threshold_dbfs"])
            if "gate_enabled" in values:
                if not isinstance(values["gate_enabled"], bool):
                    raise ValueError("gate_enabled must be a boolean")
                self._gate_enabled = values["gate_enabled"]
            if "model_output_gate" in values:
                if not isinstance(values["model_output_gate"], bool):
                    raise ValueError("model_output_gate must be a boolean")
                self._model_gate = values["model_output_gate"]
            if "output_gain_db" in values:
                self._output_gain_db = float(values["output_gain_db"])
            if "input_gain_db" in values:
                self._mic_gain_db = float(values["input_gain_db"])
            if "muted" in values:
                if not isinstance(values["muted"], bool):
                    raise ValueError("muted must be a boolean")
                if not self.enrollment_status.startswith("enrolled:") and not values["muted"]:
                    raise ValueError("Complete voice enrollment before unmuting the virtual microphone")
                self._muted = values["muted"]

    def request_gate_calibration(self) -> None:
        if self.pipeline is None:
            raise RuntimeError("Start VoiceMask before calibrating")
        self.pipeline.request_gate_calibration()

    def enroll_voice(self) -> None:
        with self._lock:
            pipeline = self.pipeline
            bundle = self.bundle
            if pipeline is None or bundle is None:
                raise RuntimeError("Start VoiceMask to record local enrollment speech")
            if not all(key in bundle.voices for key in ("train_emb", "train_mu", "train_sd", "train_group")):
                raise RuntimeError("Enrollment pool is unavailable; load the original .pt checkpoint to export it")
            self.enrollment_status = "recording 20 seconds of speech"
        try:
            audio = pipeline.record_enrollment_audio(20.0)
            with tempfile.TemporaryDirectory(prefix="voicemask-enroll-") as directory:
                result_path = Path(directory) / "passing-voices.npz"
                script = Path(__file__).resolve().parents[1] / "scripts" / "enroll_voice.py"
                try:
                    result = subprocess.run(
                        [sys.executable, str(script), str(bundle.path), str(result_path)],
                        input=audio.astype("<f4", copy=False).tobytes(),
                        check=True,
                        capture_output=True,
                        timeout=1800,
                    )
                except subprocess.CalledProcessError as exc:
                    detail = (exc.stderr or exc.stdout).decode("utf-8", errors="replace").strip()
                    raise RuntimeError(detail or "Enrollment subprocess failed") from exc
                if result.stdout:
                    print(result.stdout.decode("utf-8", errors="replace").strip())
                with np.load(result_path, allow_pickle=False) as data:
                    profile = {key: data[key].copy() for key in data.files}
            save_path = self._enrollment_path()
            temporary = save_path.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.savez_compressed(file, **profile)
            temporary.chmod(0o600)
            temporary.replace(save_path)
            with self._lock:
                for key in ("emb", "mu", "sd", "group"):
                    bundle.voices[key] = profile[key]
                self.enrollment_profiles = profile
                self.enrollment_status = f"enrolled: {len(profile['mu'])} passing voices"
                self.selected_voice = 0
        except Exception as exc:
            with self._lock:
                self.enrollment_status = f"enrollment failed: {exc}"
            raise

    def request_enrollment(self) -> None:
        with self._lock:
            if self.pipeline is None:
                raise RuntimeError("Start VoiceMask to record local enrollment speech")
            if self.bundle is None:
                raise RuntimeError("Load a model before enrollment")
            if not all(key in self.bundle.voices for key in ("train_emb", "train_mu", "train_sd", "train_group")):
                raise RuntimeError("Enrollment pool is unavailable; load the original .pt checkpoint to export it")
            if self.enrollment_worker is not None and self.enrollment_worker.is_alive():
                raise RuntimeError("Voice enrollment is already in progress")
            self.pipeline.update_controls({"muted": True})
            self._muted = True
            self.enrollment_worker = threading.Thread(
                target=self.enroll_voice,
                name="voicemask-enrollment",
                daemon=True,
            )
            self.enrollment_worker.start()

    def control_state(self) -> dict[str, Any]:
        with self._lock:
            pipeline = self.pipeline
            bundle = self.bundle
            stats = pipeline.stats() if pipeline is not None else self.last_stats
            voice_count = (
                len(bundle.voices["mu"])
                if bundle is not None and self.enrollment_status.startswith("enrolled:")
                else 0
            )
            state: dict[str, Any] = {
                "state": self.state,
                "error": self.error,
                "model_name": bundle.manifest["name"] if bundle else "",
                "model_arch": bundle.manifest["arch"] if bundle else "",
                "selected_mic": self.selected_mic,
                "selected_voice": self.selected_voice,
                "microphones": self.available_inputs(),
                "voice_count": voice_count,
                "voice_labels": [
                    f"Voice {i + 1} — {float(self.enrollment_profiles['shift_st'][i]):+.1f} st, "
                    f"source cosine {float(self.enrollment_profiles['cos_src'][i]):.3f}"
                    for i in range(voice_count)
                ],
                "enrollment_status": self.enrollment_status,
                "input_gain_db": self._mic_gain_db,
                "gate_threshold_dbfs": self._gate_threshold_dbfs,
                "gate_enabled": self._gate_enabled,
                "output_gain_db": self._output_gain_db,
                "model_output_gate": self._model_gate,
                "muted": pipeline.muted if pipeline is not None else self._muted,
            }
            if pipeline is not None:
                state.update(pipeline.control_state())
            if stats is not None:
                state.update({
                    "block_ms": pipeline.block_ms if pipeline is not None else (
                        float(bundle.manifest["block_in"]) / float(bundle.manifest["sample_rate_in"]) * 1000
                    ),
                    "p50_ms": stats.p50_ms,
                    "p95_ms": stats.p95_ms,
                    "max_ms": stats.max_ms,
                    "rtf": stats.real_time_factor,
                    "underruns": stats.underruns,
                    "input_dropped_blocks": stats.input_dropped_blocks,
                    "output_dropped_blocks": stats.output_dropped_blocks,
                })
            else:
                state.update({
                    "block_ms": (
                        float(bundle.manifest["block_in"]) / float(bundle.manifest["sample_rate_in"]) * 1000
                        if bundle is not None else 0.0
                    ),
                    "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "rtf": 0.0,
                    "underruns": 0, "input_dropped_blocks": 0, "output_dropped_blocks": 0,
                    "input_rms_dbfs": -120.0, "input_peak_dbfs": -120.0,
                    "output_rms_dbfs": -120.0, "output_peak_dbfs": -120.0,
                    "gate_open": False, "calibration_status": "not calibrated",
                })
            return state

    def accept_upload(self, uploaded: Path, filename: str, *, trust_unsafe_checkpoint: bool) -> dict[str, str]:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pt", ".vcbundle"}:
            raise ValueError("Choose a .pt checkpoint or .vcbundle file")
        if suffix == ".pt" and not trust_unsafe_checkpoint:
            raise ValueError("Confirm that you only load checkpoints you trained or trust")
        source = uploaded.with_suffix(suffix)
        uploaded.replace(source)
        try:
            return self.load_model(source, trust_unsafe_checkpoint=trust_unsafe_checkpoint)
        finally:
            source.unlink(missing_ok=True)
