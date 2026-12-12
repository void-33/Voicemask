from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from voicemask.audio import PulseAudioBackend
from voicemask.bundle import Bundle
from voicemask.engine import Engine, run_golden_selftest


SAMPLE_RATE = 16_000
BLOCK_SIZE = 320
TEST_DURATION_SECONDS = 4
TONE_DURATION_SECONDS = 3
TONE_HZ = 440.0
TONE_AMPLITUDE = 0.2


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _make_test_bundle(path: Path) -> None:
    input_info = helper.make_tensor_value_info(
        "audio", TensorProto.FLOAT, [1, BLOCK_SIZE]
    )
    output_info = helper.make_tensor_value_info(
        "out", TensorProto.FLOAT, [1, BLOCK_SIZE]
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", ["audio"], ["out"])],
        "TEST_ONLY_synthetic_pass_through",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="voicemask-test-only",
    )
    model.ir_version = min(model.ir_version, 10)
    onnx.checker.check_model(model)
    model_bytes = model.SerializeToString()
    audio = _synthetic_audio()
    manifest = {
        "bundle_version": 1,
        "name": "TEST_ONLY synthetic audio route",
        "arch": "test_only_identity",
        "sample_rate_in": SAMPLE_RATE,
        "sample_rate_out": SAMPLE_RATE,
        "block_in": BLOCK_SIZE,
        "block_out": BLOCK_SIZE,
        "algorithmic_delay_samples": 0,
        "warmup_blocks": 0,
        "model": "model.onnx",
        "sha256": hashlib.sha256(model_bytes).hexdigest(),
        "inputs": {"audio": {"role": "audio_in", "shape": [1, BLOCK_SIZE]}},
        "audio_out": "out",
        "states": [],
        "voice_meta": {},
        "golden_tolerance": 1e-6,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("model.onnx", model_bytes)
        archive.writestr("init_states.npz", _npz_bytes())
        archive.writestr(
            "voices.npz",
            _npz_bytes(
                emb=np.zeros((1, 1), dtype=np.float32),
                mu=np.zeros(1, dtype=np.float32),
                sd=np.ones(1, dtype=np.float32),
                group=np.zeros(1, dtype=np.int64),
            ),
        )
        archive.writestr(
            "golden.npz",
            _npz_bytes(audio=audio, out=audio.copy()),
        )


def _synthetic_audio() -> np.ndarray:
    sample_count = SAMPLE_RATE * TEST_DURATION_SECONDS
    tone_samples = SAMPLE_RATE * TONE_DURATION_SECONDS
    time_axis = np.arange(tone_samples, dtype=np.float32) / SAMPLE_RATE
    tone = TONE_AMPLITUDE * np.sin(2.0 * np.pi * TONE_HZ * time_axis)
    return np.pad(tone, (0, sample_count - tone_samples)).astype(np.float32)


def _record_source(
    process: subprocess.Popen[bytes],
    sample_count: int,
    result: dict[str, object],
) -> None:
    try:
        if process.stdout is None:
            raise RuntimeError("PulseAudio capture stdout is not open")
        raw = PulseAudioBackend._read_exact(process.stdout, sample_count * 4)
        result["audio"] = np.frombuffer(raw, dtype="<f4").copy()
    except Exception as exc:
        result["error"] = exc


def main() -> None:
    print(
        "TEST ONLY: routing a generated 440 Hz tone through an identity ONNX bundle. "
        "The physical microphone is never opened."
    )
    original_default = PulseAudioBackend().default_input()
    backend = PulseAudioBackend()
    recorder: subprocess.Popen[bytes] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="voicemask-route-test-") as directory:
            bundle_path = Path(directory) / "TEST_ONLY_synthetic_route.vcbundle"
            _make_test_bundle(bundle_path)
            bundle = Bundle.load(bundle_path)
            run_golden_selftest(bundle)
            engine = Engine(bundle, threads=1, seed=0, allow_spinning=False)
            backend.create_virtual_mic()
            if "voicemask_mic" not in backend.list_inputs():
                raise RuntimeError("VoiceMask source did not appear in the system source list")
            backend.open_test_output(SAMPLE_RATE, BLOCK_SIZE)
            recorder = subprocess.Popen(
                [
                    "pacat",
                    "--record",
                    "--raw",
                    "--format=float32le",
                    "--channels=1",
                    f"--rate={SAMPLE_RATE}",
                    "--latency-msec=20",
                    "--device=voicemask_mic",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            sample_count = SAMPLE_RATE * TEST_DURATION_SECONDS
            capture_result: dict[str, object] = {}
            capture_thread = threading.Thread(
                target=_record_source,
                args=(recorder, sample_count, capture_result),
                name="voicemask-test-capture",
            )
            capture_thread.start()
            time.sleep(0.1)
            test_audio = _synthetic_audio()
            for start in range(0, sample_count, BLOCK_SIZE):
                block = test_audio[start : start + BLOCK_SIZE]
                backend.write(engine.process(block))
            capture_thread.join(timeout=TEST_DURATION_SECONDS + 4)
            if capture_thread.is_alive():
                raise RuntimeError("Timed out reading the virtual-microphone test signal")
            if "error" in capture_result:
                raise RuntimeError(f"Could not capture the virtual-mic test signal: {capture_result['error']}")
            captured = np.asarray(capture_result["audio"], dtype=np.float32)
            projection = np.exp(
                -2j * np.pi * TONE_HZ * np.arange(captured.size) / SAMPLE_RATE
            )
            amplitude = float(2.0 * abs(np.mean(captured * projection)))
            if amplitude < TONE_AMPLITUDE * 0.25:
                raise RuntimeError(
                    f"Virtual-microphone routing did not recover the test tone "
                    f"(measured tone amplitude {amplitude:.4f})"
                )
            print(
                f"PASS: synthetic tone appeared at voicemask_mic "
                f"(measured 440 Hz amplitude {amplitude:.3f})."
            )
            if backend.default_input() != original_default:
                raise RuntimeError("The default microphone changed during the route test")
            print("PASS: default microphone remained unchanged.")
    finally:
        if recorder is not None:
            if recorder.poll() is None:
                recorder.terminate()
                try:
                    recorder.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    recorder.kill()
                    recorder.wait()
        try:
            backend.close()
        finally:
            backend.cleanup()


if __name__ == "__main__":
    main()
