from __future__ import annotations

import argparse
import math
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from voicemask.audio import PulseAudioBackend
from voicemask.bundle import Bundle
from voicemask.engine import Engine
from voicemask.gate import NoiseGate, OutputProcessor, calibrated_threshold_dbfs, measure_levels


def _capture(source: str, sample_rate: int, seconds: int) -> np.ndarray:
    count = sample_rate * seconds
    process = subprocess.Popen(
        [
            "pacat",
            "--record",
            "--raw",
            "--format=float32le",
            "--channels=1",
            f"--rate={sample_rate}",
            "--latency-msec=20",
            f"--device={source}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        if process.stdout is None:
            raise RuntimeError("PulseAudio capture stream did not open")
        raw = bytearray()
        while len(raw) < count * 4:
            part = process.stdout.read(count * 4 - len(raw))
            if not part:
                details = process.stderr.read().decode(errors="replace") if process.stderr else ""
                raise RuntimeError(f"Audio capture ended early: {details}")
            raw.extend(part)
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    values = np.frombuffer(raw, dtype="<f4").copy()
    if not np.isfinite(values).all():
        raise RuntimeError("Audio capture contains non-finite samples")
    return values


def _dbfs(samples: np.ndarray) -> tuple[float, float]:
    return measure_levels(samples)


def _process(
    bundle: Bundle,
    audio: np.ndarray,
    *,
    voice_index: int,
    threads: int,
    model_gate: bool,
    threshold_dbfs: float,
    gain_db: float,
    ceiling_dbfs: float,
    input_gate_enabled: bool,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    manifest = bundle.manifest
    block_in = int(manifest["block_in"])
    block_out = int(manifest["block_out"])
    if audio.size % block_in:
        raise ValueError("Captured audio duration must be an exact number of bundle blocks")
    model_gate_name = next(
        (
            name
            for name, spec in manifest["inputs"].items()
            if spec["role"] == "param" and name == "use_gate"
        ),
        None,
    )
    if model_gate_name is None:
        raise ValueError("Bundle has no `use_gate` parameter to compare on and off")
    gate = NoiseGate(
        int(manifest["sample_rate_in"]),
        block_in,
        threshold_dbfs=threshold_dbfs,
    )
    processor = OutputProcessor(
        int(manifest["sample_rate_out"]),
        target_gain_db=gain_db,
        limiter_ceiling_dbfs=ceiling_dbfs,
    )
    engine = Engine(bundle, threads=threads, seed=0, allow_spinning=False)
    engine.warmup()
    raw_outputs: list[np.ndarray] = []
    final_outputs: list[np.ndarray] = []
    for start in range(0, audio.size, block_in):
        source = audio[start : start + block_in]
        result = gate.process(source)
        input_audio = result.audio if input_gate_enabled else source
        output = engine.process(
            input_audio,
            voice_index=voice_index,
            params={model_gate_name: float(model_gate)},
        )
        raw_outputs.append(output)
        envelope = result.envelope
        if envelope.size != block_out:
            envelope = np.interp(
                np.linspace(0.0, 1.0, block_out, endpoint=False),
                np.linspace(0.0, 1.0, envelope.size, endpoint=False),
                envelope,
            ).astype(np.float32)
        final_outputs.append(
            processor.process(output, envelope if input_gate_enabled else None)
        )
    raw_audio = np.concatenate(raw_outputs)
    processed_audio = np.concatenate(final_outputs)
    return processed_audio, _dbfs(raw_audio), _dbfs(processed_audio)


def _record_virtual_source(
    process: subprocess.Popen[bytes],
    samples: int,
    result: dict[str, object],
) -> None:
    try:
        if process.stdout is None:
            raise RuntimeError("Virtual-microphone capture stream did not open")
        raw = bytearray()
        while len(raw) < samples * 4:
            part = process.stdout.read(samples * 4 - len(raw))
            if not part:
                details = process.stderr.read().decode(errors="replace") if process.stderr else ""
                raise RuntimeError(f"Virtual-microphone recording ended early: {details}")
            raw.extend(part)
        result["audio"] = np.frombuffer(raw, dtype="<f4").copy()
    except Exception as exc:
        result["error"] = exc


def _route_and_measure(
    backend: PulseAudioBackend,
    signals: list[np.ndarray],
    sample_rate: int,
    block_out: int,
) -> list[tuple[float, float]]:
    gap_samples = round(sample_rate * 0.5)
    capture_samples = sum(len(signal) for signal in signals) + gap_samples * (len(signals) - 1)
    recorder = subprocess.Popen(
        [
            "pacat",
            "--record",
            "--raw",
            "--format=float32le",
            "--channels=1",
            f"--rate={sample_rate}",
            "--latency-msec=20",
            "--device=voicemask_mic",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    result: dict[str, object] = {}
    reader = threading.Thread(
        target=_record_virtual_source,
        args=(recorder, capture_samples + round(sample_rate * 0.5), result),
        name="voicemask-virtual-level-capture",
    )
    reader.start()
    try:
        time.sleep(0.25)
        for index, signal in enumerate(signals):
            for start in range(0, signal.size, block_out):
                block = signal[start : start + block_out]
                if block.size != block_out:
                    block = np.pad(block, (0, block_out - block.size))
                backend.write(block)
                time.sleep(block_out / sample_rate)
            if index < len(signals) - 1:
                silence = np.zeros(block_out, dtype=np.float32)
                for _ in range(math.ceil(gap_samples / block_out)):
                    backend.write(silence)
                    time.sleep(block_out / sample_rate)
        reader.join(timeout=3)
        if reader.is_alive():
            raise RuntimeError("Timed out capturing the VoiceMask virtual source")
        if "error" in result:
            raise RuntimeError(f"Virtual-source capture failed: {result['error']}")
        audio = np.asarray(result["audio"], dtype=np.float32)
    finally:
        if recorder.poll() is None:
            recorder.terminate()
            try:
                recorder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                recorder.kill()
                recorder.wait()
        if reader.is_alive():
            reader.join(timeout=2)
    # Ignore each segment's first and last 250 ms to avoid PulseAudio start/stop latency.
    margins = round(sample_rate * 0.25)
    results = []
    segment_start = round(sample_rate * 0.5)
    for signal in signals:
        segment_stop = min(audio.size, segment_start + len(signal))
        segment = audio[min(segment_start + margins, segment_stop) : max(
            min(segment_stop - margins, audio.size),
            min(segment_start + margins, segment_stop),
        )]
        if segment.size == 0:
            raise RuntimeError("Virtual-source capture contained no audio for a test segment")
        results.append(_dbfs(segment))
        segment_start += len(signal) + gap_samples
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure headset input and anonymized virtual-mic levels without saving audio."
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--mic")
    parser.add_argument("--voice", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--limiter-ceiling-dbfs", type=float, default=-1.0)
    parser.add_argument("--speech-only", action="store_true")
    parser.add_argument("--threshold-dbfs", type=float)
    args = parser.parse_args()

    backend = PulseAudioBackend()
    source = args.mic or backend.default_input()
    if source == "voicemask_mic" or source.endswith(".monitor"):
        raise SystemExit("Select a physical mic source, not a VoiceMask or monitor source.")
    bundle = Bundle.load(args.bundle)
    sample_rate = int(bundle.manifest["sample_rate_in"])
    if sample_rate != 16_000:
        raise ValueError("This capture helper currently requires a 16 kHz bundle")
    print(f"TEST: in-memory mic level capture only; selected source: {source}")
    if args.speech_only:
        if args.threshold_dbfs is None:
            parser.error("--speech-only requires --threshold-dbfs from a quiet calibration")
        print("Speak normally for 10 seconds.")
        speech = _capture(source, sample_rate, 10)
        threshold = args.threshold_dbfs
        silence_peak = silence_rms = None
    else:
        print("Stay silent for 10 seconds, then speak normally for 10 seconds.")
        silence = _capture(source, sample_rate, 10)
        speech = _capture(source, sample_rate, 10)
        silence_peak, silence_rms = _dbfs(silence)
        threshold = calibrated_threshold_dbfs(silence[: sample_rate * 3], sample_rate)
    speech_peak, speech_rms = _dbfs(speech)
    if silence_peak is not None and silence_rms is not None:
        print(f"Input silence: peak {silence_peak:.2f} dBFS, RMS {silence_rms:.2f} dBFS")
    print(
        f"Input speech: peak {speech_peak:.2f} dBFS, RMS {speech_rms:.2f} dBFS"
    )
    print(f"3-second quiet calibration threshold (+6 dB above 95th-percentile 20ms RMS): {threshold:.2f} dBFS")

    outputs = []
    for enabled in (True, False):
        _, engine_levels, limiter_levels = _process(
            bundle,
            speech,
            voice_index=args.voice,
            threads=args.threads,
            model_gate=enabled,
            threshold_dbfs=threshold,
            gain_db=args.gain_db,
            ceiling_dbfs=args.limiter_ceiling_dbfs,
            input_gate_enabled=False,
        )
        output, _, gated_levels = _process(
            bundle,
            speech,
            voice_index=args.voice,
            threads=args.threads,
            model_gate=enabled,
            threshold_dbfs=threshold,
            gain_db=args.gain_db,
            ceiling_dbfs=args.limiter_ceiling_dbfs,
            input_gate_enabled=True,
        )
        outputs.append(output)
        label = "model output gate ON" if enabled else "model output gate OFF"
        print(
            f"Engine {label}, input gate bypassed (baseline): "
            f"peak {engine_levels[0]:.2f} dBFS, RMS {engine_levels[1]:.2f} dBFS; "
            f"after target gain + limiter only: "
            f"peak {limiter_levels[0]:.2f} dBFS, RMS {limiter_levels[1]:.2f} dBFS; "
            f"with runtime input gate + limiter: "
            f"peak {gated_levels[0]:.2f} dBFS, RMS {gated_levels[1]:.2f} dBFS"
        )

    backend.create_virtual_mic()
    try:
        backend.open_test_output(sample_rate, int(bundle.manifest["block_out"]))
        for name, key in (
            ("virtual_sink", "voicemask_sink"),
            ("virtual_source", "voicemask_mic"),
        ):
            result = subprocess.run(
                ["pactl", f"get-{ 'sink' if name == 'virtual_sink' else 'source' }-volume", key],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            print(f"{name} volume: {result.stdout.strip().replace(chr(10), ' ')}")
        virtual_levels = _route_and_measure(
            backend,
            outputs,
            sample_rate,
            int(bundle.manifest["block_out"]),
        )
        for label, levels in zip(("model output gate ON", "model output gate OFF"), virtual_levels, strict=True):
            print(f"Virtual mic {label}: peak {levels[0]:.2f} dBFS, RMS {levels[1]:.2f} dBFS")
    finally:
        backend.close()
        backend.cleanup()
    print("No microphone samples were written to disk; system defaults were not changed.")


if __name__ == "__main__":
    main()
