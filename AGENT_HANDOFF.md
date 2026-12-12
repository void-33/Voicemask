# Agent Handoff

## Goal

This repository is a local real-time voice anonymization prototype. The next engineering task may be to evaluate and integrate a different real-time model supplied by a collaborator. Do not assume its checkpoint can be loaded by the current v6 exporter: the checkpoint format, model implementation, tensor signatures, causal state, sample rate, and dependencies may all differ.

First establish what the collaborator is providing: model source or package, configuration, intended license/redistribution terms, and the inference checkpoint if an end-to-end export test is needed. A checkpoint alone does not include executable model architecture in a way this application can use. Do not run pickle-based loading for an untrusted checkpoint.

Do not transfer this project's owner-specific `.pt` checkpoints, generated `.vcbundle` files, chunk variants, enrolled profiles, or recordings for the architecture integration. They are not dependencies. Use the collaborator's own model implementation and checkpoint when available. If only architecture source is available, implement and test the adapter with a small deterministic fixture, and request a compatible test checkpoint only when needed to validate real export/parity/performance.

## Current Architecture

There are two deliberately separated layers:

- Exporter: architecture-specific PyTorch code converts a checkpoint to a static-shape ONNX `.vcbundle`.
- Runtime: `voicemask/bundle.py` validates the bundle and `voicemask/engine.py` executes it using ONNX Runtime. Runtime inputs, state tensors, block sizes, sample rates, and delay come from the manifest.

The current exporter supports only `rt_v6_causal`. It reconstructs model classes and causal feature code from `realtime-v6_2_lookahead.ipynb` through `voicemask_reference_code/`, then exports a cached `StreamingStep` graph. The v6/v6.2 model is a 16 kHz mono voice-conversion/anonymization network operating on 320-sample (20 ms) frames. Its causal content encoder uses a convolutional front end, a four-frame lookahead convolution, and causal attention/convolution blocks. A FiLM speaker adapter with causal EMA normalization conditions content features, and a causal NSF HiFi-GAN vocoder synthesizes audio from harmonic excitation and pitch/loudness controls. The streaming wrapper carries encoder, attention, normalization, pitch-feature, excitation, and vocoder state explicitly. v6.2 adds pitch-control lookahead and vocoder lookahead; chunk alignment can add further delay. Treat the bundle manifest as authoritative for the exact exported block size, delay, and state list.

The normal live path is physical microphone -> capture -> input ring -> ONNX inference -> output ring -> PulseAudio-compatible playback into a null sink -> remapped virtual source -> call application. Failure and mute paths produce silence, never microphone bypass. The Linux backend is `pactl`/`pacat` based and targets PulseAudio or PipeWire's PulseAudio compatibility service.

## Code Map

- `voicemask/bundle.py`: bundle ZIP layout, manifest checks, hashes, voice arrays.
- `voicemask/engine.py`: ONNX Runtime session, state progression, self-test, WAV processing, benchmark.
- `voicemask/live.py`: live threads, ring buffers, fail-safe output, gating, stats.
- `voicemask/audio/linux_pulse.py`: virtual mic lifecycle and `pacat` I/O.
- `voicemask/app.py`, `voicemask/ui/server.py`: local controller and browser interface.
- `exporters/export_checkpoint.py`: architecture registry and safe-first checkpoint inspection.
- `exporters/rt_v6_causal.py`: current v6/v6.2 adapter, invoking the reference export in a subprocess.
- `voicemask_reference_code/export_rt_v6.py`, `stream_rt_v6.py`, `extract_nbmodel.py`: architecture-specific export and streaming implementation.
- `realtime-v6_2_lookahead.ipynb`: source of the model classes/configuration and training context; its saved cell outputs are not a substitute for rerunning tests.
- `tests/test_bundle_and_engine.py`: bundle/runtime, ring-buffer, gate, and fail-safe tests.
- `PIPELINE_SPEC.md`: design history, bundle contract, known risks, and acceptance criteria. Treat actual code and current artifact metadata as authority where historical spec text differs.

## Integrating Another Architecture

Keep the user-facing pipeline unchanged: physical mic -> capture -> input ring -> model inference -> output ring -> virtual mic -> call app. Keep the runtime and bundle engine architecture-agnostic unless a concrete bundle-contract limitation is demonstrated. If the collaborator's architecture differs, add an architecture-specific exporter registered by its `arch` string; do not force it through the v6 exporter or rewrite the live pipeline around model-specific assumptions. Its output should satisfy the existing bundle contract: `manifest.json`, static `model.onnx`, `init_states.npz`, `voices.npz`, and deterministic `golden.npz`. Every recurrent/cache value must be an explicit state input/output. Test the bundle using the existing engine before considering runtime changes.

For the supplied model, determine and record:

- Checkpoint keys, config schema, expected model code/version, and safe-loading behavior.
- Input/output sample rates, channels, block duration, algorithmic delay, and required host-side resampling.
- Whether inference is causal; all future-context/lookahead and warm-up requirements.
- State tensor names/shapes and reset behavior; noise/random input behavior; speaker/voice conditioning.
- Required ONNX opset/operators and ONNX Runtime providers; CPU baseline before trying GPU.
- Export parity tolerance and a fixed-input golden test.

If the model needs a new role or runtime behavior not represented by the manifest, document why a bundle version change is necessary. Do not put DSP or architecture constants into the host runtime just to make one exporter work.

Recommended implementation order:

1. Inspect the collaborator's code/config/checkpoint format and identify its true streaming API. Confirm causality, lookahead, state, sample rate, conditioning, and license; do not infer these from a model name.
2. Prototype a stateful single-step wrapper and compare it to the model's trusted offline reference on fixed audio/conditioning. Make randomness an explicit input or disable it for parity tests.
3. Export that step to ONNX with static shapes and explicit state inputs/outputs. Add a registry entry and exporter module; keep PyTorch imports inside the export subprocess.
4. Build a `.vcbundle` with a manifest, initialized states, voice/conditioning data and golden vectors. Run bundle validation, golden self-test, parity/equivalence, and CPU benchmark.
5. Only add manifest roles or bump the bundle version if the new architecture cannot be represented by the current contract. Only modify engine/live/audio code when a tested, model-agnostic requirement proves it necessary.
6. Validate the existing tests and the new architecture tests. Then benchmark on the target machine and run a controlled loopback/live-mic test, confirming that mute and failures remain silence.

The current v6 exporter uses `load_state_dict(strict=True)` and must continue to do so. Never hide key mismatches with `strict=False`; report missing/unexpected keys and resolve the model-version mismatch.

## Grounded Status And Caveats

- `pyproject.toml` allows Python >=3.11, while `.python-version` pins 3.12.15; the working workspace venv is Python 3.12.15.
- `PIPELINE_SPEC.md` includes planned behavior as well as facts. Windows/macOS audio, alternate backends, and several UI features are not implemented.
- `PIPELINE_SPEC.md` contains historical v6.2 chunk-2/120 ms assumptions. Older chunk variants and generated bundles are not required for integrating another architecture. Inspect the manifest of any bundle actually being tested rather than relying on stale fixed delay values.
- The documented AC benchmark p95 is 66.627 ms for an 80 ms block, above the 56 ms target. Battery, long-call, end-to-end latency, and call-app acceptance remain unverified.
- The notebook contains saved outputs but its current VS Code notebook summary reports no cells executed in the active session. Treat the checked-in Python exporter and recorded artifacts as evidence, not notebook execution state.
- `test-artifacts/` is ignored and contains synthetic/random test models and benchmark files. These generated chunks are not required for the handoff. Names containing `TEST_ONLY` are not trained models and must not be used for quality or live-microphone evaluation. `LivePipeline` explicitly rejects these test-only bundles.
- Voice enrollment depends on SpeechBrain and local ECAPA weights. Treat enrolled speaker embeddings and source audio as biometric/private data; do not add personal recordings to the handoff archive.
- The current v6 export may need `--trust-unsafe-checkpoint` for a trusted local file. Only use it when the checkpoint source is trusted; a PyTorch pickle can execute code. The collaborator's checkpoint format and safe-loading requirements must be assessed separately.

## Suggested Validation Sequence

Run the narrow tests first, then test on the target hardware:

```bash
uv sync --extra export --extra enroll --extra test
uv run pytest -q
```

After the collaborator's exporter creates a bundle, run `uv run voicemask selftest <bundle>` and `uv run voicemask bench <bundle> --threads 1,2,4,8 --iterations 200`; use the collaborator's checkpoint with the architecture-specific parity test. The benchmark returns failure when p95 exceeds 0.7 of block duration; report the number rather than weakening the threshold. Compare the manifest's block duration to the benchmark result. For a live check, first run `uv run voicemask devices`, then use headphones and a physical mic, start the UI, and select `VoiceMask_Microphone` in the call application. Do not test a private call until the audio route, mute behavior, and failure-to-silence behavior are verified.
