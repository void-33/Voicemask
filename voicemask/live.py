from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .bundle import Bundle
from .engine import Engine
from .gate import NoiseGate, OutputProcessor, amplitude_to_dbfs, measure_levels
from .ring import BlockRing, SampleRing


LOGGER = logging.getLogger("voicemask.live")


class AudioBackend(Protocol):
    def create_virtual_mic(self) -> None: ...

    def open(
        self,
        input_name: str,
        sample_rate_in: int,
        sample_rate_out: int,
        block_in: int,
        block_out: int,
    ) -> None: ...

    def read(self) -> np.ndarray: ...

    def write(self, samples: np.ndarray) -> None: ...

    def close(self) -> None: ...

    def cleanup(self) -> None: ...


@dataclass(frozen=True)
class LiveStats:
    p50_ms: float
    p95_ms: float
    max_ms: float
    real_time_factor: float
    underruns: int
    input_dropped_blocks: int
    output_dropped_blocks: int
    drift_dropped_samples: int
    stalled_blocks: int
    nonfinite_blocks: int
    added_buffer_latency_ms: float


class LivePipeline:
    def __init__(
        self,
        bundle: Bundle,
        backend: AudioBackend,
        *,
        input_name: str,
        threads: int,
        allow_spinning: bool,
        voice_index: int = 0,
        gate_threshold_dbfs: float = -44.0,
        gate_enabled: bool = True,
        input_gain_db: float = 0.0,
        output_gain_db: float = 0.0,
        limiter_ceiling_dbfs: float = -1.0,
        model_output_gate: bool = True,
    ) -> None:
        test_markers = ("test_only", "test-only")
        bundle_identity = " ".join(
            (
                bundle.path.name,
                str(bundle.manifest["name"]),
                str(bundle.manifest["arch"]),
            )
        ).lower()
        if any(marker in bundle_identity for marker in test_markers):
            raise ValueError(
                "Test-only bundles cannot be used with a live microphone. "
                "Use a trained, trusted .vcbundle."
            )
        self.bundle = bundle
        self.backend = backend
        self.input_name = input_name
        self.voice_index = voice_index
        self.engine = Engine(
            bundle,
            threads=threads,
            allow_spinning=allow_spinning,
            seed=None,
        )
        manifest = bundle.manifest
        self.sample_rate = int(manifest["sample_rate_in"])
        self.block_in = int(manifest["block_in"])
        self.block_out = int(manifest["block_out"])
        self.block_ms = self.block_in / self.sample_rate * 1000.0
        self.output_rate = int(manifest["sample_rate_out"])
        self.noise_gate = NoiseGate(
            self.sample_rate,
            self.block_in,
            threshold_dbfs=gate_threshold_dbfs,
        )
        self.output_processor = OutputProcessor(
            self.output_rate,
            target_gain_db=output_gain_db,
            limiter_ceiling_dbfs=limiter_ceiling_dbfs,
        )
        self.gate_enabled = gate_enabled
        self.input_gain_db = input_gain_db
        self.muted = False
        self.model_output_gate = model_output_gate
        self._settings_lock = threading.Lock()
        self._calibration_requested = threading.Event()
        self._enrollment_requested = threading.Event()
        self._enrollment_done = threading.Event()
        self._enrollment_lock = threading.Lock()
        self._enrollment_blocks: list[np.ndarray] = []
        self._enrollment_error: Exception | None = None
        self._enrollment_target_samples = 0
        self._enrollment_samples_count = 0
        self._calibration_status = "not calibrated"
        self._pending_threshold_dbfs: float | None = None
        self.input_rms_dbfs = -120.0
        self.input_peak_dbfs = -120.0
        self.output_rms_dbfs = -120.0
        self.output_peak_dbfs = -120.0
        self.gate_open = False
        self.prefill_samples = self.block_out + round(self.output_rate * 0.01)
        capacity_samples = self.block_out * 4
        if self.prefill_samples >= capacity_samples:
            capacity_samples = self.prefill_samples + self.block_out
        self.input_ring = BlockRing(4, self.block_in)
        self.output_ring = SampleRing(capacity_samples, self.block_out)
        self.stop_event = threading.Event()
        self.started_event = threading.Event()
        self.failed_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._failure: Exception | None = None
        self._timings: deque[tuple[float, float]] = deque(maxlen=100_000)
        self._timing_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.underruns = 0
        self.drift_dropped_samples = 0
        self.stalled_blocks = 0
        self.nonfinite_blocks = 0
        self._above_drift_target_since: float | None = None
        self._last_input_time: float | None = None
        self._overload_warned = False

    def run(self) -> LiveStats:
        if self.stop_event.is_set():
            raise RuntimeError("Pipeline has already been stopped")
        self.engine.warmup()
        try:
            self.backend.create_virtual_mic()
            self.backend.open(
                self.input_name,
                self.sample_rate,
                self.output_rate,
                self.block_in,
                self.block_out,
            )
            self._threads = [
                threading.Thread(target=self._playback_loop, name="voicemask-playback"),
                threading.Thread(target=self._inference_loop, name="voicemask-inference"),
                threading.Thread(target=self._capture_loop, name="voicemask-capture"),
            ]
            for thread in self._threads:
                thread.start()
            self.started_event.set()
            self._log_power_warning()
            while not self.stop_event.wait(0.05):
                if self.failed_event.is_set():
                    LOGGER.error("VoiceMask stopped after a live-pipeline error: %s", self._failure)
                    self.stop_event.set()
                    break
                self._warn_if_overloaded()
        except KeyboardInterrupt:
            self.stop_event.set()
        except Exception:
            self.stop_event.set()
            raise
        finally:
            self.stop_event.set()
            self.input_ring.close()
            try:
                self.backend.close()
            finally:
                for thread in self._threads:
                    thread.join()
                self.backend.cleanup()
        stats = self.stats()
        LOGGER.info(
            "Live totals: p50=%.3f ms p95=%.3f ms max=%.3f ms RTF=%.3f "
            "underruns=%d input_dropped=%d output_dropped=%d drift_dropped_samples=%d "
            "buffer_added_latency=%.3f ms",
            stats.p50_ms,
            stats.p95_ms,
            stats.max_ms,
            stats.real_time_factor,
            stats.underruns,
            stats.input_dropped_blocks,
            stats.output_dropped_blocks,
            stats.drift_dropped_samples,
            stats.added_buffer_latency_ms,
        )
        if self._failure is not None:
            raise RuntimeError(f"VoiceMask stopped on an audio-processing error: {self._failure}") from self._failure
        return stats

    def stop(self) -> None:
        self.stop_event.set()

    def control_state(self) -> dict[str, float | bool | str]:
        stats = self.stats()
        with self._settings_lock:
            return {
                "input_rms_dbfs": self.input_rms_dbfs,
                "input_peak_dbfs": self.input_peak_dbfs,
                "output_rms_dbfs": self.output_rms_dbfs,
                "output_peak_dbfs": self.output_peak_dbfs,
                "gate_threshold_dbfs": self.noise_gate.threshold_dbfs,
                "gate_enabled": self.gate_enabled,
                "gate_open": self.gate_open,
                "model_output_gate": self.model_output_gate,
                "output_gain_db": self.output_processor.target_gain_db,
                "limiter_ceiling_dbfs": self.output_processor.limiter_ceiling_dbfs,
                "calibration_status": self._calibration_status,
                "input_gain_db": self.input_gain_db,
                "muted": self.muted,
                "block_ms": self.block_ms,
                "underruns": stats.underruns,
                "input_dropped_blocks": stats.input_dropped_blocks,
                "output_dropped_blocks": stats.output_dropped_blocks,
                "p50_ms": stats.p50_ms,
                "p95_ms": stats.p95_ms,
                "max_ms": stats.max_ms,
                "rtf": stats.real_time_factor,
            }

    def update_controls(self, values: dict[str, object]) -> None:
        allowed = {
            "gate_threshold_dbfs",
            "gate_enabled",
            "model_output_gate",
            "input_gain_db",
            "output_gain_db",
            "muted",
        }
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown control setting(s): {', '.join(sorted(unknown))}")
        with self._settings_lock:
            if "gate_threshold_dbfs" in values:
                self.noise_gate.threshold_dbfs = float(values["gate_threshold_dbfs"])
                self._calibration_status = "manual threshold"
            if "gate_enabled" in values:
                self.gate_enabled = self._require_bool(values["gate_enabled"], "gate_enabled")
                if not self.gate_enabled:
                    self.noise_gate.reset()
            if "input_gain_db" in values:
                gain = float(values["input_gain_db"])
                if not np.isfinite(gain) or not -30.0 <= gain <= 24.0:
                    raise ValueError("Input gain must be between -30 and +24 dB")
                self.input_gain_db = gain
            if "model_output_gate" in values:
                self.model_output_gate = self._require_bool(
                    values["model_output_gate"],
                    "model_output_gate",
                )
            if "output_gain_db" in values:
                self.output_processor.target_gain_db = float(values["output_gain_db"])
            if "muted" in values:
                self.muted = self._require_bool(values["muted"], "muted")
                if self.muted:
                    self.output_ring.clear()

    @staticmethod
    def _require_bool(value: object, name: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
        return value

    def request_gate_calibration(self) -> None:
        with self._settings_lock:
            if self._calibration_status == "recording":
                raise RuntimeError("Noise-gate calibration is already in progress")
            self._calibration_status = "recording"
            self.input_ring.clear()
            self.output_ring.clear()
            self._calibration_requested.set()

    def record_enrollment_audio(self, seconds: float = 20.0) -> np.ndarray:
        if not np.isfinite(seconds) or seconds < 1.0 or seconds > 30.0:
            raise ValueError("Enrollment recording duration must be from 1 to 30 seconds")
        if self.stop_event.is_set() or not any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("Start VoiceMask before recording enrollment audio")
        if self.sample_rate != 16_000:
            raise RuntimeError("Voice enrollment currently requires a 16 kHz model bundle")
        with self._enrollment_lock:
            if self._enrollment_requested.is_set() and not self._enrollment_done.is_set():
                raise RuntimeError("Voice enrollment recording is already in progress")
            self._enrollment_blocks = []
            self._enrollment_error = None
            self._enrollment_target_samples = round(self.sample_rate * seconds)
            self._enrollment_samples_count = 0
            self._enrollment_done.clear()
            self._enrollment_requested.set()
        with self._settings_lock:
            was_muted = self.muted
            self.muted = True
        self.input_ring.clear()
        self.output_ring.clear()
        try:
            if not self._enrollment_done.wait(timeout=seconds + 15.0):
                raise TimeoutError("Timed out recording enrollment speech")
            with self._enrollment_lock:
                if self._enrollment_error is not None:
                    raise RuntimeError(f"Enrollment capture failed: {self._enrollment_error}") from self._enrollment_error
                audio = np.concatenate(self._enrollment_blocks).astype(np.float32, copy=False)
            required = round(self.sample_rate * seconds)
            if audio.size < required:
                raise RuntimeError("Enrollment recording ended before enough speech was captured")
            return audio[:required].copy()
        finally:
            self._enrollment_requested.clear()
            with self._settings_lock:
                self.muted = was_muted
            self.input_ring.clear()
            self.output_ring.clear()
            self.engine.reset()

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set() and not self.failed_event.is_set():
            try:
                block = self.backend.read()
                if block.size != self.block_in or not np.isfinite(block).all():
                    raise ValueError("Audio backend returned a malformed or non-finite block")
                raw_block = np.clip(block, -1.0, 1.0)
                if self._enrollment_requested.is_set():
                    with self._enrollment_lock:
                        self._enrollment_blocks.append(raw_block.copy())
                        self._enrollment_samples_count += raw_block.size
                        if self._enrollment_samples_count >= self._enrollment_target_samples:
                            self._enrollment_done.set()
                with self._settings_lock:
                    input_gain_db = self.input_gain_db
                block = np.clip(
                    raw_block * np.float32(10.0 ** (input_gain_db / 20.0)),
                    -1.0,
                    1.0,
                )
                if self._calibration_requested.is_set():
                    self._capture_noise_calibration(block)
                else:
                    self.input_ring.put(block)
            except Exception as exc:
                if not self.stop_event.is_set():
                    self._fail(exc)
                return

    def _capture_noise_calibration(self, first_block: np.ndarray) -> None:
        required = self.sample_rate * 3
        chunks = [first_block.copy()]
        total = first_block.size
        while total < required and not self.stop_event.is_set():
            block = self.backend.read()
            if block.size != self.block_in or not np.isfinite(block).all():
                raise ValueError("Audio backend returned a malformed block during noise calibration")
            block = np.clip(block, -1.0, 1.0)
            chunks.append(block.copy())
            total += block.size
        if total < required:
            self._calibration_requested.clear()
            return
        quiet_audio = np.concatenate(chunks)[:required]
        with self._settings_lock:
            threshold = self.noise_gate.calibrate(quiet_audio)
            self._pending_threshold_dbfs = threshold
            self._calibration_status = f"calibrated at {threshold:.1f} dBFS"
        self.engine.reset()
        self.input_ring.clear()
        self.output_ring.clear()
        self._calibration_requested.clear()

    def _inference_loop(self) -> None:
        while not self.stop_event.is_set() and not self.failed_event.is_set():
            block = self.input_ring.get(timeout=0.1)
            if block is None:
                continue
            with self._settings_lock:
                if self._pending_threshold_dbfs is not None:
                    self.noise_gate.threshold_dbfs = self._pending_threshold_dbfs
                    self._pending_threshold_dbfs = None
                gate_enabled = self.gate_enabled
                model_output_gate = self.model_output_gate
                gate_result = self.noise_gate.process(block)
                if not gate_enabled:
                    gate_audio = block
                    gate_envelope = np.ones(block.size, dtype=np.float32)
                    gate_open = True
                else:
                    gate_audio = gate_result.audio
                    gate_envelope = gate_result.envelope
                    gate_open = gate_result.open
                self.input_rms_dbfs = gate_result.input_rms_dbfs
                self.input_peak_dbfs = gate_result.input_peak_dbfs
                self.gate_open = gate_open
            now = time.monotonic()
            if self._last_input_time is not None and now - self._last_input_time > 1.0:
                self.engine.reset()
                self.output_ring.clear()
                with self._stats_lock:
                    self.stalled_blocks += 1
            self._last_input_time = now
            started = time.perf_counter()
            nonfinite_before = self.engine.nonfinite_count
            try:
                params = {
                    name: float(model_output_gate)
                    for name, spec in self.engine.inputs.items()
                    if spec["role"] == "param" and name == "use_gate"
                }
                output = self.engine.process(
                    gate_audio,
                    voice_index=self.voice_index,
                    params=params,
                )
            except Exception as exc:
                self._fail(exc)
                return
            elapsed = time.perf_counter() - started
            if self.engine.nonfinite_count > nonfinite_before:
                with self._stats_lock:
                    self.nonfinite_blocks += 1
            if elapsed > 1.0:
                self.engine.reset()
                self.output_ring.clear()
                self._record_timing(elapsed)
                with self._stats_lock:
                    self.stalled_blocks += 1
                self.output_ring.put_block(np.zeros(self.block_out, dtype=np.float32))
                continue
            if not np.isfinite(output).all():
                self.engine.reset()
                output = np.zeros(self.block_out, dtype=np.float32)
                with self._stats_lock:
                    self.nonfinite_blocks += 1
            if gate_enabled and gate_envelope.size != output.size:
                gate_envelope = np.interp(
                    np.linspace(0.0, 1.0, output.size, endpoint=False),
                    np.linspace(0.0, 1.0, gate_envelope.size, endpoint=False),
                    gate_envelope,
                ).astype(np.float32)
            with self._settings_lock:
                output = self.output_processor.process(
                    output,
                    gate_envelope if gate_enabled else None,
                )
                if self.muted:
                    output.fill(0.0)
            output_peak, output_rms = measure_levels(output)
            with self._settings_lock:
                self.output_peak_dbfs = output_peak
                self.output_rms_dbfs = output_rms
            self.output_ring.put_block(output)
            self._record_timing(elapsed)
            self._correct_drift()

    def _playback_loop(self) -> None:
        block = np.zeros(self.block_out, dtype=np.float32)
        primed = False
        while not self.stop_event.is_set():
            if self.failed_event.is_set():
                block.fill(0)
            elif not primed:
                if self.output_ring.available < self.prefill_samples:
                    time.sleep(min(self.block_ms / 1000.0, 0.01))
                    continue
                primed = True
                continue
            elif not self.output_ring.read_exact_into(block):
                self.output_ring.clear()
                primed = False
                block.fill(0)
                with self._stats_lock:
                    self.underruns += 1
            with self._settings_lock:
                if self.muted:
                    block.fill(0)
            try:
                self.backend.write(block)
            except Exception as exc:
                if not self.stop_event.is_set():
                    self._fail(exc)
                return
    def _correct_drift(self) -> None:
        target = self.prefill_samples
        now = time.monotonic()
        if self.output_ring.available > target + self.block_out:
            if self._above_drift_target_since is None:
                self._above_drift_target_since = now
            elif now - self._above_drift_target_since >= 5.0:
                drop_samples = max(1, round(self.output_rate * 0.01))
                removed = self.output_ring.drop_quiet(
                    drop_samples,
                    max(1, round(self.output_rate * 0.005)),
                )
                with self._stats_lock:
                    self.drift_dropped_samples += removed
                self._above_drift_target_since = now
        else:
            self._above_drift_target_since = None

    def _record_timing(self, elapsed: float) -> None:
        now = time.monotonic()
        with self._timing_lock:
            self._timings.append((now, elapsed * 1000.0))

    def _warn_if_overloaded(self) -> None:
        now = time.monotonic()
        with self._timing_lock:
            values = [elapsed for timestamp, elapsed in self._timings if now - timestamp <= 10.0]
        if len(values) >= 2 and float(np.percentile(values, 95)) > 0.8 * self.block_ms:
            if not self._overload_warned:
                LOGGER.warning(
                    "Processing p95 is above 80%% of the %.1f ms block; input/output rings are bounded.",
                    self.block_ms,
                )
                self._overload_warned = True
        else:
            self._overload_warned = False

    @staticmethod
    def _log_power_warning() -> None:
        warnings: list[str] = []
        try:
            result = subprocess.run(
                ["powerprofilesctl", "get"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            profile = result.stdout.strip()
            if profile == "power-saver":
                warnings.append("power-saver profile is active")
        except (OSError, subprocess.SubprocessError):
            profile = "unknown"
        mains = []
        for path in Path("/sys/class/power_supply").glob("*"):
            try:
                if (path / "type").read_text(encoding="utf-8").strip() == "Mains":
                    mains.append((path / "online").read_text(encoding="utf-8").strip() == "1")
            except OSError:
                continue
        if mains and not any(mains):
            warnings.append("battery power is active")
        if warnings:
            LOGGER.warning("POWER WARNING: %s. Live performance may be unstable.", " and ".join(warnings))
        else:
            LOGGER.info("Power state: profile=%s AC=%s", profile, "connected" if any(mains) else "unknown")

    def _fail(self, error: Exception) -> None:
        self._failure = error
        self.failed_event.set()
        with self._enrollment_lock:
            self._enrollment_error = error
            self._enrollment_done.set()
        self.input_ring.clear()
        self.output_ring.clear()
        LOGGER.error("Live audio processing failed; virtual-mic output is silence: %s", error)

    def stats(self) -> LiveStats:
        with self._timing_lock:
            values = np.asarray([elapsed for _, elapsed in self._timings], dtype=np.float64)
        p50 = float(np.percentile(values, 50)) if values.size else 0.0
        p95 = float(np.percentile(values, 95)) if values.size else 0.0
        maximum = float(np.max(values)) if values.size else 0.0
        with self._stats_lock:
            underruns = self.underruns
            drift_dropped = self.drift_dropped_samples
            stalled = self.stalled_blocks
            nonfinite = self.nonfinite_blocks
        return LiveStats(
            p50_ms=p50,
            p95_ms=p95,
            max_ms=maximum,
            real_time_factor=p95 / self.block_ms if self.block_ms else 0.0,
            underruns=underruns,
            input_dropped_blocks=self.input_ring.dropped_blocks,
            output_dropped_blocks=self.output_ring.dropped_blocks,
            drift_dropped_samples=drift_dropped,
            stalled_blocks=stalled,
            nonfinite_blocks=nonfinite,
            added_buffer_latency_ms=self.prefill_samples / self.output_rate * 1000.0,
        )
