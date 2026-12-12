from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from voicemask.bundle import Bundle
from voicemask.engine import Engine
from voicemask.gate import NoiseGate, OutputProcessor, calibrated_threshold_dbfs, measure_levels
from voicemask.ring import BlockRing, SampleRing


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _toy_model() -> bytes:
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 3])
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1])
    history = helper.make_tensor_value_info("history_in", TensorProto.FLOAT, [1, 1])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])
    history_out = helper.make_tensor_value_info("history_out", TensorProto.FLOAT, [1, 1])
    starts = numpy_helper.from_array(np.array([2], dtype=np.int64), "starts")
    ends = numpy_helper.from_array(np.array([3], dtype=np.int64), "ends")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    steps = numpy_helper.from_array(np.array([1], dtype=np.int64), "steps")
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["audio", "scale"], ["scaled"]),
            helper.make_node("Add", ["scaled", "history_in"], ["out"]),
            helper.make_node(
                "Slice", ["audio", "starts", "ends", "axes", "steps"], ["history_out"]
            ),
        ],
        "stateful_one_pole_test",
        [audio, scale, history],
        [output, history_out],
        initializer=[starts, ends, axes, steps],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="voicemask-test",
    )
    model.ir_version = min(model.ir_version, 10)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _write_bundle(
    path: Path,
    *,
    role: str = "audio_in",
    version: int = 1,
    bad_hash: bool = False,
    include_state: bool = True,
) -> None:
    model = _toy_model()
    manifest = {
        "bundle_version": version,
        "name": "test one-pole",
        "arch": "test_stateful_filter",
        "sample_rate_in": 8000,
        "sample_rate_out": 8000,
        "block_in": 3,
        "block_out": 3,
        "algorithmic_delay_samples": 0,
        "warmup_blocks": 0,
        "model": "model.onnx",
        "sha256": "0" * 64 if bad_hash else hashlib.sha256(model).hexdigest(),
        "inputs": {
            "audio": {"role": role, "shape": [1, 3]},
            "scale": {"role": "param", "shape": [1], "default": 0.5},
        },
        "audio_out": "out",
        "states": [{"in": "history_in", "out": "history_out", "init": "history0"}],
        "voice_meta": {},
        "golden_tolerance": 1e-5,
    }
    initial_states = {"history0": np.zeros((1, 1), dtype=np.float32)} if include_state else {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("model.onnx", model)
        archive.writestr("init_states.npz", _npz_bytes(**initial_states))
        archive.writestr(
            "voices.npz",
            _npz_bytes(
                emb=np.zeros((1, 2), dtype=np.float32),
                mu=np.zeros(1, dtype=np.float32),
                sd=np.ones(1, dtype=np.float32),
                group=np.zeros(1, dtype=np.int64),
            ),
        )
        archive.writestr("golden.npz", _npz_bytes())


def test_rejects_unknown_bundle_version(tmp_path: Path) -> None:
    path = tmp_path / "unknown-version.vcbundle"
    _write_bundle(path, version=9)
    with pytest.raises(ValueError, match="Unsupported bundle_version"):
        Bundle.load(path)


def test_rejects_model_hash_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "bad-hash.vcbundle"
    _write_bundle(path, bad_hash=True)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        Bundle.load(path)


def test_rejects_missing_initial_state(tmp_path: Path) -> None:
    path = tmp_path / "missing-state.vcbundle"
    _write_bundle(path, include_state=False)
    with pytest.raises(ValueError, match="Initial state arrays are missing"):
        Bundle.load(path)


def test_rejects_unknown_input_role(tmp_path: Path) -> None:
    path = tmp_path / "unknown-role.vcbundle"
    _write_bundle(path, role="unrecognized")
    with pytest.raises(ValueError, match="Unknown input role"):
        Bundle.load(path)


def test_toy_bundle_runs_with_its_own_shapes_and_state(tmp_path: Path) -> None:
    path = tmp_path / "toy.vcbundle"
    _write_bundle(path)
    engine = Engine(Bundle.load(path), seed=0)

    first = engine.process(np.array([0.1, 0.2, 0.3], dtype=np.float32))
    second = engine.process(np.array([1, 1, 1], dtype=np.float32))

    np.testing.assert_allclose(first, [0.05, 0.1, 0.15])
    np.testing.assert_allclose(second, [0.8, 0.8, 0.8])


def test_block_ring_drops_oldest_whole_block() -> None:
    ring = BlockRing(2, 2)
    ring.put(np.array([1, 1], dtype=np.float32))
    ring.put(np.array([2, 2], dtype=np.float32))
    ring.put(np.array([3, 3], dtype=np.float32))

    assert ring.dropped_blocks == 1
    np.testing.assert_array_equal(ring.get(timeout=0), [2, 2])
    np.testing.assert_array_equal(ring.get(timeout=0), [3, 3])


def test_sample_ring_overrun_drops_oldest_block_and_reads_exactly() -> None:
    ring = SampleRing(capacity_samples=4, block_size=2)
    ring.put_block(np.array([1, 1], dtype=np.float32))
    ring.put_block(np.array([2, 2], dtype=np.float32))
    ring.put_block(np.array([3, 3], dtype=np.float32))
    result = np.empty(2, dtype=np.float32)

    assert ring.dropped_blocks == 1
    assert ring.read_exact_into(result)
    np.testing.assert_array_equal(result, [2, 2])
    assert ring.read_exact_into(result)
    np.testing.assert_array_equal(result, [3, 3])
    assert not ring.read_exact_into(result)


def test_live_pipeline_emits_silence_after_engine_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voicemask import live

    path = tmp_path / "live-test.vcbundle"
    _write_bundle(path)
    bundle = Bundle.load(path)

    class FailingEngine:
        nonfinite_count = 0
        inputs: dict[str, dict[str, object]] = {}

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.calls = 0

        def warmup(self) -> None:
            return

        def process(
            self,
            block: np.ndarray,
            *,
            voice_index: int,
            params: dict[str, float] | None = None,
        ) -> np.ndarray:
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("injected inference failure")
            return np.asarray(block * 0.25, dtype=np.float32)

        def reset(self) -> None:
            return

    class FakeBackend:
        def __init__(self) -> None:
            self.closed = False
            self.writes: list[np.ndarray] = []

        def create_virtual_mic(self) -> None:
            return

        def open(
            self,
            _input_name: str,
            _sample_rate_in: int,
            _sample_rate_out: int,
            _block_in: int,
            _block_out: int,
        ) -> None:
            return

        def read(self) -> np.ndarray:
            if self.closed:
                raise RuntimeError("closed")
            return np.ones(3, dtype=np.float32)

        def write(self, samples: np.ndarray) -> None:
            self.writes.append(samples.copy())
            import time

            time.sleep(0.001)

        def close(self) -> None:
            self.closed = True

        def cleanup(self) -> None:
            return

    monkeypatch.setattr(live, "Engine", FailingEngine)
    backend = FakeBackend()
    pipeline = live.LivePipeline(
        bundle,
        backend,
        input_name="physical-mic",
        threads=1,
        allow_spinning=False,
    )
    with pytest.raises(RuntimeError, match="injected inference failure"):
        pipeline.run()

    assert backend.writes
    assert all(not np.any(block) for block in backend.writes)


def test_live_pipeline_rejects_test_only_bundle_before_audio_setup(tmp_path: Path) -> None:
    from voicemask.live import LivePipeline

    path = tmp_path / "TEST_ONLY_random.vcbundle"
    _write_bundle(path)

    class UnusedBackend:
        def create_virtual_mic(self) -> None:
            raise AssertionError("test-only bundle reached audio setup")

        def open(
            self,
            _input_name: str,
            _sample_rate_in: int,
            _sample_rate_out: int,
            _block_in: int,
            _block_out: int,
        ) -> None:
            return

        def read(self) -> np.ndarray:
            raise AssertionError("test-only bundle reached audio capture")

        def write(self, _samples: np.ndarray) -> None:
            raise AssertionError("test-only bundle reached audio playback")

        def close(self) -> None:
            return

        def cleanup(self) -> None:
            return

    with pytest.raises(ValueError, match="Test-only bundles"):
        LivePipeline(
            Bundle.load(path),
            UnusedBackend(),
            input_name="physical-mic",
            threads=1,
            allow_spinning=False,
        )


def test_noise_gate_calibrates_and_outputs_silence_below_threshold() -> None:
    sample_rate = 1000
    gate = NoiseGate(sample_rate, 100, threshold_dbfs=-35.0)
    quiet = np.full(sample_rate * 3, 0.003, dtype=np.float32)
    threshold = gate.calibrate(quiet)
    assert threshold == pytest.approx(-44.4576, abs=0.1)

    silence = gate.process(np.full(100, 0.002, dtype=np.float32))
    assert not silence.open
    assert not np.any(silence.audio)


def test_noise_gate_has_hangover_then_20ms_fade_to_silence() -> None:
    gate = NoiseGate(1000, 100, threshold_dbfs=-35.0)
    speech = gate.process(np.full(100, 0.2, dtype=np.float32))
    assert speech.open
    assert speech.envelope[0] == pytest.approx(0.0)
    assert speech.envelope[-1] == pytest.approx(1.0)

    first_quiet = gate.process(np.zeros(100, dtype=np.float32))
    second_quiet = gate.process(np.zeros(100, dtype=np.float32))
    final_quiet = gate.process(np.zeros(100, dtype=np.float32))
    assert np.all(first_quiet.envelope == 1)
    assert np.all(second_quiet.envelope == 1)
    assert final_quiet.envelope[0] == pytest.approx(1.0)
    assert final_quiet.envelope[19] == pytest.approx(0.0)
    assert np.all(final_quiet.audio[20:] == 0)
    assert not gate.process(np.zeros(100, dtype=np.float32)).open


def test_output_processor_applies_target_gain_and_limiter() -> None:
    processor = OutputProcessor(target_gain_db=6.0, limiter_ceiling_dbfs=-1.0)
    output = processor.process(np.array([0.1, -0.5, 0.25], dtype=np.float32))
    _, rms_dbfs = measure_levels(output)
    ceiling = 10 ** (-1.0 / 20.0)

    assert float(np.max(np.abs(output))) == pytest.approx(ceiling)
    assert np.max(np.abs(output)) <= ceiling
    assert rms_dbfs < 0


def test_calibration_rejects_less_than_three_seconds() -> None:
    with pytest.raises(ValueError, match="at least 3 seconds"):
        calibrated_threshold_dbfs(np.zeros(100), 1000)


def test_runtime_controls_validate_input_gain_and_require_enrollment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voicemask.app import RuntimeController

    controller = RuntimeController(cache_dir=tmp_path)
    monkeypatch.setattr(controller, "available_inputs", lambda: [])
    controller.update_controls({"input_gain_db": 6.0})
    assert controller.control_state()["input_gain_db"] == 6.0
    with pytest.raises(ValueError, match="Input Gain"):
        controller.update_controls({"input_gain_db": 30.0})
    with pytest.raises(ValueError, match="Complete voice enrollment"):
        controller.update_controls({"muted": False})


def test_enrollment_candidates_must_pass_notebook_cosine_and_pitch_rules() -> None:
    import runpy

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "enroll_voice.py"))
    passing_voices = module["_passing_voices"]
    pool = np.eye(12, dtype=np.float32)
    manifest = {
        "voice_meta": {
            "pitch_split_logf0": 4.4,
            "min_pitch_shift_st": 3.0,
            "source_cos_max": 0.65,
            "pool_cos_max": 0.9,
            "pseudo_mix_k": [3, 4],
            "pitch_policy": "same_gender",
        }
    }
    voices = {
        "train_emb": pool,
        "train_mu": np.full(12, 4.8, dtype=np.float32),
        "train_sd": np.full(12, 0.1, dtype=np.float32),
        "train_group": np.ones(12, dtype=np.int64),
    }
    result = passing_voices(
        manifest,
        voices,
        np.eye(12, dtype=np.float32)[0],
        source_mu=4.5,
    )
    assert len(result["mu"]) > 0
    assert np.all(result["cos_src"] < 0.65)
    assert np.all(result["cos_pool"] < 0.9)
    assert np.all(np.abs(result["shift_st"]) >= 3.0)
    assert np.all(result["group"] == 1)
