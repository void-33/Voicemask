from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


_MIN_AMPLITUDE = 1e-12


def amplitude_to_dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), _MIN_AMPLITUDE))


def measure_levels(samples: np.ndarray) -> tuple[float, float]:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot measure an empty audio buffer")
    if not np.isfinite(values).all():
        raise ValueError("Audio level measurement received non-finite samples")
    peak = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
    return amplitude_to_dbfs(peak), amplitude_to_dbfs(rms)


def calibrated_threshold_dbfs(
    samples: np.ndarray,
    sample_rate: int,
    *,
    margin_db: float = 6.0,
    window_ms: float = 20.0,
) -> float:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or values.size < sample_rate * 3:
        raise ValueError("Noise calibration requires at least 3 seconds of audio")
    if not np.isfinite(values).all():
        raise ValueError("Noise calibration received non-finite samples")
    window = max(1, round(sample_rate * window_ms / 1000.0))
    usable = values.size // window * window
    windows = values[:usable].reshape(-1, window).astype(np.float64)
    rms = np.sqrt(np.mean(windows * windows, axis=1))
    floor_dbfs = float(np.percentile([amplitude_to_dbfs(v) for v in rms], 95))
    return min(-6.0, max(-80.0, floor_dbfs + margin_db))


@dataclass(frozen=True)
class GateResult:
    audio: np.ndarray
    envelope: np.ndarray
    open: bool
    input_peak_dbfs: float
    input_rms_dbfs: float


class NoiseGate:
    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        *,
        threshold_dbfs: float = -44.0,
        hangover_ms: float = 200.0,
        fade_ms: float = 20.0,
    ) -> None:
        if sample_rate <= 0 or block_size <= 0:
            raise ValueError("sample_rate and block_size must be positive")
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.hangover_samples = round(sample_rate * hangover_ms / 1000.0)
        self.fade_samples = max(1, round(sample_rate * fade_ms / 1000.0))
        self._threshold_dbfs = -44.0
        self.threshold_dbfs = threshold_dbfs
        self._remaining_hangover = 0
        self._gain = 0.0

    @property
    def threshold_dbfs(self) -> float:
        return self._threshold_dbfs

    @threshold_dbfs.setter
    def threshold_dbfs(self, value: float) -> None:
        threshold = float(value)
        if not math.isfinite(threshold) or not -80.0 <= threshold <= -6.0:
            raise ValueError("Noise-gate threshold must be between -80 and -6 dBFS")
        self._threshold_dbfs = threshold

    def calibrate(self, samples: np.ndarray, *, margin_db: float = 6.0) -> float:
        threshold = calibrated_threshold_dbfs(
            samples,
            self.sample_rate,
            margin_db=margin_db,
        )
        self.threshold_dbfs = threshold
        self.reset()
        return threshold

    def reset(self) -> None:
        self._remaining_hangover = 0
        self._gain = 0.0

    def process(self, block: np.ndarray) -> GateResult:
        values = np.asarray(block, dtype=np.float32).reshape(-1)
        if values.size != self.block_size:
            raise ValueError(f"Expected {self.block_size} samples, got {values.size}")
        peak_dbfs, rms_dbfs = measure_levels(values)
        detected = rms_dbfs >= self.threshold_dbfs
        if detected:
            self._remaining_hangover = self.hangover_samples
            envelope = np.ones(values.size, dtype=np.float32)
            if self._gain < 1.0:
                count = min(self.fade_samples, values.size)
                envelope[:count] = np.linspace(
                    self._gain,
                    1.0,
                    count,
                    dtype=np.float32,
                )
                if count < values.size:
                    envelope[count:] = 1.0
            self._gain = 1.0
        elif self._remaining_hangover >= values.size:
            self._remaining_hangover -= values.size
            envelope = np.ones(values.size, dtype=np.float32)
        elif self._remaining_hangover > 0 or self._gain > 0:
            held = min(self._remaining_hangover, values.size)
            self._remaining_hangover = 0
            envelope = np.zeros(values.size, dtype=np.float32)
            envelope[:held] = 1.0
            fade = min(self.fade_samples, values.size - held)
            if fade:
                envelope[held : held + fade] = np.linspace(
                    self._gain,
                    0.0,
                    fade,
                    endpoint=True,
                    dtype=np.float32,
                )
            self._gain = 0.0
        else:
            envelope = np.zeros(values.size, dtype=np.float32)
            self._gain = 0.0
        gate_open = bool(np.any(envelope))
        return GateResult(
            audio=values * envelope,
            envelope=envelope,
            open=gate_open,
            input_peak_dbfs=peak_dbfs,
            input_rms_dbfs=rms_dbfs,
        )


class OutputProcessor:
    def __init__(
        self,
        sample_rate: int = 16_000,
        *,
        target_gain_db: float = 0.0,
        limiter_ceiling_dbfs: float = -1.0,
        limiter_release_ms: float = 50.0,
    ) -> None:
        if sample_rate <= 0 or limiter_release_ms <= 0:
            raise ValueError("sample_rate and limiter_release_ms must be positive")
        self.sample_rate = sample_rate
        self.limiter_release_ms = limiter_release_ms
        self._target_gain_db = 0.0
        self._limiter_ceiling_dbfs = -1.0
        self._limiter_gain = 1.0
        self.target_gain_db = target_gain_db
        self.limiter_ceiling_dbfs = limiter_ceiling_dbfs

    @property
    def target_gain_db(self) -> float:
        return self._target_gain_db

    @target_gain_db.setter
    def target_gain_db(self, value: float) -> None:
        gain = float(value)
        if not math.isfinite(gain) or not -30.0 <= gain <= 12.0:
            raise ValueError("Output target gain must be between -30 and +12 dB")
        self._target_gain_db = gain

    @property
    def limiter_ceiling_dbfs(self) -> float:
        return self._limiter_ceiling_dbfs

    @limiter_ceiling_dbfs.setter
    def limiter_ceiling_dbfs(self, value: float) -> None:
        ceiling = float(value)
        if not math.isfinite(ceiling) or not -12.0 <= ceiling <= -0.1:
            raise ValueError("Limiter ceiling must be between -12 and -0.1 dBFS")
        self._limiter_ceiling_dbfs = ceiling

    def process(self, audio: np.ndarray, envelope: np.ndarray | None = None) -> np.ndarray:
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not np.isfinite(values).all():
            return np.zeros_like(values)
        if envelope is not None:
            gain = np.asarray(envelope, dtype=np.float32).reshape(-1)
            if gain.size != values.size:
                raise ValueError("Output envelope must match audio length")
            values = values * gain
        values = values * np.float32(10.0 ** (self.target_gain_db / 20.0))
        ceiling = 10.0 ** (self.limiter_ceiling_dbfs / 20.0)
        peak = float(np.max(np.abs(values))) if values.size else 0.0
        required_gain = min(1.0, ceiling / peak) if peak > 0 else 1.0
        if required_gain < self._limiter_gain:
            self._limiter_gain = required_gain
        else:
            duration = values.size / self.sample_rate
            release = 1.0 - math.exp(
                -duration / (self.limiter_release_ms / 1000.0)
            )
            self._limiter_gain = min(
                required_gain,
                self._limiter_gain + (1.0 - self._limiter_gain) * release,
            )
        values = values * np.float32(self._limiter_gain)
        return np.clip(values, -ceiling, ceiling)
