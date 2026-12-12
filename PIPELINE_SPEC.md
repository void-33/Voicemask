# VoiceMask: local real-time voice anonymization pipeline (build specification)

Audience: a coding agent. Follow this document; where it says MUST, do not substitute your own design. Where something is marked UNVERIFIED, test it on the target machine before relying on it.

## 0. Goal and non-goals
Build a local desktop app: the user loads a trained model, the app creates (or uses) a virtual microphone, and any app on the laptop (Google Meet, Zoom, Discord, OBS) hears the anonymized voice. No cloud, no network calls at runtime.

Non-goals: training, improving model quality, multi-user serving, mobile.

Primary target: **Linux** with PipeWire (pipewire-pulse) or PulseAudio. Windows and macOS are phase 2. The user's notebook has a local path under `/home/`, which suggests Linux; confirm with `uname` and `pactl info` before starting.

## 1. Facts already established (do not redo the design around different assumptions)
Source: `realtime_v6_2_lookahead.ipynb` (supersedes `realtime_v6.ipynb`). Both v6 and v6.2 checkpoints use `arch = rt_v6_causal`; they differ by config keys.

- 16 kHz mono. Frame = 320 samples (20 ms). About 62.7 M parameters (v6 shapes).
- `ContentEncoder`: causal conv front end, lookahead conv (4 future frames), 8 causal attention + conv-module blocks, no positional encoding.
- `FiLMAdapter` with `CausalEMANorm`; causal NSF-HiFi-GAN with a phase-carrying harmonic source; causal YIN/loudness/pitch statistics.
- v6.2 adds `PITCH_LOOKAHEAD_FRAMES = 3` (controls of frame t come from frame t+3; no extra delay) and `VOC_LOOKAHEAD_FRAMES = 2` (`decoder.pre_ahead`; +40 ms delay). Keys absent in a config mean 0.
- Algorithmic delay beyond the block: v6 80 ms, v6.2 120 ms.
- The inference checkpoint holds weights, config and speaker-pool statistics, **no model code**. Section 3 handles this.

**Two caches, same idea, different coverage.**
| | Notebook `StreamingContentEncoder` | Supplied `StreamingStep` |
|---|---|---|
| Encoder conv, KV and conv-module state | cached | cached |
| Adapter norm | re-run over the last 128 content frames (restarts from the prior at window start) | recursive state |
| Vocoder | re-run with 16 frames of left context | cached |
| Pitch features | state carried | state carried |
| Form | Python, growing tensor shapes | one static-shape ONNX graph |
The pipeline MUST use `StreamingStep`; the notebook engine is a reference, not the runtime.

Measured with random (untrained) weights on a synthetic 2.4 s signal, 2 threads of a Xeon 2.1 GHz:
| Check | v6 | v6.2 |
|---|---|---|
| Notebook KV engine vs whole-clip, deterministic | 82 dB SNR | 87 dB |
| `StreamingStep` vs whole-clip | 71 dB | 73 dB |
| ONNX vs PyTorch step, max abs error | 5e-5 | 4e-5 |
| ONNX block time p50 / p95 | 55 / 62 ms per 80 ms | 34 / 46 ms per 40 ms |
| Notebook KV engine, PyTorch, median | about 190 ms per 80 ms | about 165 ms per 80 ms |

v6.2 forces chunk 2 (the chunk must divide both lookaheads, 4 and 2). Its p95 here exceeds the 40 ms block, so it did **not** pass on this machine; the laptop benchmark decides.

Not verified: any trained checkpoint, audio quality, behaviour past 128 frames, the laptop's speed, audio device code. The new notebook's saved outputs appear to predate its cache code (no "KV cache vs window re-encode" line).

MUST: ONNX Runtime, not PyTorch eager; default chunk chosen by the exporter (v6: 4, v6.2: 2).

## 2. Architecture
```
 real mic ─► capture thread ─► input ring ─► inference thread ─► output ring ─► playback thread ─► virtual sink ─► virtual mic ─► Meet/Zoom/...
                                              (ONNX Runtime)
                       control UI (localhost) ◄── engine status / commands
```
Two layers, strictly separated:

- **Exporter** (offline, needs PyTorch, architecture-specific): `.pt` → `.vcbundle`.
- **Runtime** (needs only numpy + onnxruntime + audio, architecture-agnostic): loads `.vcbundle`. It MUST NOT import torch or contain any model-specific constant (no 320, 16000, 192, 4). Everything comes from the manifest.

Language: Python 3.11+. The heavy work is native code in ONNX Runtime, which releases the GIL. Do not rewrite in Rust/C++ unless profiling shows Python overhead above 5 ms per block.

## 3. Model bundle contract (the architecture-independence mechanism)
A `.vcbundle` is an uncompressed zip:

| File | Content |
|---|---|
| `manifest.json` | see below |
| `model.onnx` | one stateful step with static shapes |
| `init_states.npz` | initial value of every state |
| `voices.npz` | `emb [N,D]`, `mu [N]`, `sd [N]`, `group [N]` |
| `golden.npz` | input audio, noise, voice and expected output, for a self-test |

Step signature: `out_audio, *new_states = step(inputs..., *states)`.

`manifest.json` (version 1), as written by `export_rt_v6.py`:
`bundle_version, name, arch, sample_rate_in, sample_rate_out, block_in, block_out, algorithmic_delay_samples, warmup_blocks, model, sha256, inputs{name:{role,shape,key?,default?}}, audio_out, states[{in,out,init}], voice_meta{pitch_split_logf0,min_pitch_shift_st}, golden_tolerance`

Input roles the runtime MUST support:
- `audio_in`: float32 in [-1,1], `block_in` samples.
- `gaussian_noise`: fresh standard normal values each block.
- `voice`: taken from `voices.npz[key]` for the selected voice; changeable between blocks.
- `param`: user-adjustable scalar with `default`.
Unknown role or unknown `bundle_version`: refuse to load with a clear message.

Rules for any future model (v7, v8, ...):
1. It may change anything inside the graph: features, encoder, vocoder, sample rate, block size, delay, number of states.
2. All DSP the model depends on (pitch, loudness, normalization, gating) lives **inside** the graph. The runtime never computes features.
3. Static shapes; every memory is an explicit state input/output; no randomness inside the graph.
4. Conditioning is expressed as `voice` inputs. A model that needs something else adds a new role, which is a bundle version bump.
5. Each architecture ships one exporter module registered by its `arch` string. The runtime never changes.

**"Upload a .pt" flow:** the app reads `arch` from the checkpoint, finds the registered exporter, runs it in a **subprocess** (the only place torch is imported), caches the bundle under `~/.local/share/voicemask/models/<sha256 of pt>.vcbundle`, then loads it. It also accepts a `.vcbundle` directly. Unknown arch: say that an exporter is needed and name the arch.

Security: `torch.load(weights_only=False)` executes arbitrary code. Show a one-time warning "only load checkpoints you trained or trust". Try `weights_only=True` first.

## 4. Reference code supplied (use it; do not rewrite from scratch)
- `extract_nbmodel.py`: copies the student classes and causal feature code out of the notebook into `nbmodel.py`.
- `stream_rt_v6.py`: `StreamingStep`, the cached forward for v6 and v6.2.
- `export_rt_v6.py`: checkpoint → bundle, with a PyTorch/ONNX parity check.

Run:
```
python extract_nbmodel.py realtime_v6_2_lookahead.ipynb
python export_rt_v6.py anon_rt_v6_inference.pt model.vcbundle        # chunk is chosen automatically
```
Tested on synthetic v6 and v6.2 checkpoints with torch 2.15 and onnxruntime 1.29, using the legacy exporter (`dynamo=False`). Pin working versions. Do not switch exporters without rerunning every test.

How the cached step works:
- Each causal conv keeps its last `pad` inputs. Attention keeps the last 127 keys and values per layer and masks unfilled slots.
- The EMA norm keeps weighted sum, weighted square sum and weight count.
- The lookahead conv keeps 4 frames. Controls are delayed 4 - PL frames, then VL more for the excitation and gate.
- `pre`/`pre_ahead` share a history of `h` frames (6 + VL).
- Harmonic source keeps phase and the previous frame values; transposed convs keep 1 frame.
- Downstream states are held at their initial values until their first real frame arrives (encoder lookahead first, then vocoder lookahead).

Required work:
1. Registry: `exporters/rt_v6_causal.py` exposing `export(pt_path, out_path, chunk)`.
2. Golden self-test and section 10 tests on the real checkpoint.
3. If `load_state_dict(strict=True)` fails, report the keys; never use `strict=False`.
4. Only if v6.2 fails the benchmark at chunk 2: add chunk-4 support by delaying the content frames 2 extra frames before the vocoder so all delays are multiples of 4 (delay becomes 160 ms instead of 120 ms). Not implemented. Verify with the equivalence test.

## 5. Voice (pseudo-speaker) selection
The exporter creates 16 voices per pitch group: mixes of 2-4 training speakers (the notebook's recipe, fixed seed).

Runtime:
1. **Calibration** (first run, optional but recommended): record 10 s of speech, estimate median F0 with a small autocorrelation estimator in the runtime (this is UI logic, not model DSP), store only the number.
2. Default list: voices in the same group as the user (`log(f0) > pitch_split_logf0` → group 1) whose `|12*log2(exp(mu)/f0_user)| >= min_pitch_shift_st`. If none, show all voices.
3. Pick one voice at session start and keep it for the whole session. Switching is allowed and applies at a block boundary with a 20 ms output crossfade.

Known gap (show it in the README): the notebook's evaluation also rejects voices too similar to the source speaker (ECAPA cosine < 0.65). The bundle does not do this, so the evaluation's privacy numbers do not directly apply to the live app. Phase 3 option: an exporter flag `--enroll my.wav` that computes the user's ECAPA embedding and filters voices at export time. Also note `SOURCE_COS_MAX`, `POOL_COS_MAX` and `PSEUDO_MIX_K` are not saved in the current inference config; the exporter uses the notebook defaults.

## 6. Runtime engine
Modules:
```
voicemask/
  bundle.py      load, validate, sha256, golden self-test
  engine.py      ORT session, state handling, process(block)->block
  ring.py        thread-safe float32 ring buffer
  audio/base.py  AudioBackend interface: list_inputs, create_virtual_mic, open(input, block), read, write, close
  audio/linux_pulse.py
  audio/portaudio.py     (Windows/macOS)
  app.py         thread orchestration, state machine
  ui/server.py + ui/static/index.html
  cli.py         voicemask run|bench|selftest|devices|export|cleanup
  exporters/     (torch only here)
tests/
```

ORT session:
- `intra_op_num_threads` = benchmark 1,2,4,6 physical cores and keep the best p95; `inter_op=1`; graph optimization ALL; execution mode sequential.
- Disable thread spinning if idle CPU use is excessive (`session.intra_op.allow_spinning=0`), but only if p95 does not get worse.
- Providers: CPU by default. Optional CUDA (`onnxruntime-gpu`) or OpenVINO, selected only if the benchmark shows lower p95. With GPU use IOBinding so states stay on the device. UNVERIFIED that either is faster for this graph.
- Feed states by name from the previous outputs, using the manifest's mapping.

Threading and buffering:
- Three threads: capture, inference, playback. No allocation-heavy work or logging in capture/playback loops.
- Run `warmup_blocks` silent blocks before opening devices, then reset states.
- Input ring holds at most 4 blocks. On overflow drop the oldest whole block and count it.
- Playback prefill target: 1 block + 10 ms. On underrun write zeros, count it, then refill to target.
- Clock drift: if output fill stays above target + 1 block for 5 s, drop 10 ms during a low-energy part with a 5 ms crossfade.
- NaN/Inf in output or states: output silence, reset states, count it.
- Overload (p95 > 0.8 × block duration over 10 s): warn in UI; suggest a larger valid chunk, closing apps or another provider.
- Reset states on start, device change, and after a stall > 1 s.

**Privacy fail-safe (MUST):** the raw microphone signal is never written to the virtual sink. On any error, crash, model reload or overload the virtual mic carries silence. There is no "bypass" button that routes raw audio. A "mute" button outputs zeros. Test this.

Input handling: apply no automatic gain, no noise suppression by default. Offer an input gain slider and a level meter; clip to [-1,1].

Latency estimate (block + algorithmic delay + compute + 30-60 ms audio I/O): v6 about 250-280 ms; v6.2 about 220-270 ms. Estimates; measure per section 10.

## 7. Linux audio (primary)
Use `pactl` and `pacat` subprocesses. They work on PulseAudio and pipewire-pulse, select devices by name, and resample to the model rate, so no Python resampler is needed. (UNVERIFIED on the target machine.)

Create the virtual mic (Chrome does not list monitor sources, so a remap source is required):
```
pactl load-module module-null-sink sink_name=voicemask_sink sink_properties=device.description=VoiceMask_Sink
pactl load-module module-remap-source master=voicemask_sink.monitor source_name=voicemask_mic source_properties=device.description=VoiceMask_Microphone
```
- Store the returned module ids in a state file; unload them (reverse order) on exit, on SIGINT/SIGTERM, and via `voicemask cleanup`. On start, remove leftovers instead of creating duplicates.
- Never change the system default source or sink without the user ticking a box.

Capture and playback (rate from the manifest):
```
pacat --record   --raw --format=float32le --channels=1 --rate=16000 --latency-msec=20 --device=<REAL_MIC>
pacat --playback --raw --format=float32le --channels=1 --rate=16000 --latency-msec=40 --device=voicemask_sink
```
- Default `<REAL_MIC>` from `pactl get-default-source`; refuse `voicemask_mic` and any `.monitor` source (feedback loop).
- Read stdout with exact-length reads; restart a dead subprocess once, then stop with an error.
- Optional "monitor myself": a third playback stream to headphones, off by default, with a headphone warning.

If pipe latency measures above 60 ms, the fallback is a native PipeWire client; do not start there.

Alternative if remap-source misbehaves on PipeWire: `pw-loopback --capture-props='media.class=Audio/Sink node.name=voicemask_sink' --playback-props='media.class=Audio/Source node.name=voicemask_mic'` (UNVERIFIED).

## 8. Windows and macOS (phase 2)
An app cannot create a microphone there without a driver.
- Windows: user installs VB-CABLE (https://vb-audio.com/Cable/). The app plays to "CABLE Input"; Meet uses "CABLE Output".
- macOS: user installs BlackHole 2ch (https://github.com/ExistentialAudio/BlackHole). The app plays to it; Meet selects it.
- Use `sounddevice` (PortAudio) with WASAPI / CoreAudio, callback streams at the device's native rate (usually 48 kHz), and a stateful polyphase resampler (`soxr.ResampleStream`) to and from the model rate. Do not resample blocks independently.
- Detect the driver; if missing, show installation instructions. Do not bundle or auto-install drivers.

## 9. UI and CLI
UI: FastAPI on **127.0.0.1 only**, one static HTML page, no CDN assets. Validate the Host and Origin headers; require a random per-launch token for state-changing requests.

Controls: load model (.pt/.vcbundle), microphone selector, voice selector with preview from a recorded 5 s sample, calibrate, start/stop, mute, output-gate toggle (any `param` input renders automatically), self-monitor, record-test.
Status: state (idle/loading/running/error), input and output meters, block time p50/p95, RTF, estimated latency, underruns, dropped blocks, provider, model name.

"Record test": record 10 s of raw input to memory, process offline, let the user play the result; keep nothing on disk unless "save" is pressed.

CLI:
```
voicemask export model.pt -o model.vcbundle [--chunk N]
voicemask selftest model.vcbundle
voicemask bench model.vcbundle           # threads/providers sweep, prints p50/p95/max/RTF, pass/fail
voicemask devices
voicemask run model.vcbundle --mic NAME --voice N
voicemask process model.vcbundle in.wav out.wav    # same engine, offline
voicemask cleanup
```

Config in `~/.config/voicemask/config.toml`: last model, mic, voice, calibration F0, threads, provider, gain.

Dependencies: runtime `numpy onnxruntime fastapi uvicorn soundfile`; export extra `torch (CPU build is enough) onnx`; phase 2 `sounddevice soxr`. Use a venv and a lock file.

## 10. Tests and acceptance criteria
Unit/integration (pytest, no audio hardware needed):
1. Bundle validation rejects wrong version, bad hash, missing state, unknown role.
2. Golden self-test passes within `golden_tolerance`.
3. Engine is architecture-agnostic: a toy bundle with a different block size, rate and state count (for example a stateful one-pole filter) runs unchanged.
4. Cached step vs whole-clip forward on the real checkpoint, 2 s of real speech, zero noise: SNR ≥ 40 dB. To compare: build the batch output as in the notebook's `_batch_reference` with `deterministic=True` (it applies `ahead(..., PITCH_LOOKAHEAD_FRAMES)`) and feed zero noise to the step; drop the first `algorithmic_delay_samples` of streamed output; ignore the final 4 + VL frames.
5. Long run: 10 minutes of speech, no NaN, memory flat, level stable.
6. Ring buffer overflow/underrun behaviour.
7. Fail-safe: raise an exception inside the engine mid-stream; assert the sink receives only zeros.

On the user's laptop:
8. `bench`: p95 ≤ 0.7 × block duration on AC power. Also run on battery and report.
9. 30 minutes in a real call: underruns < 1 per minute, no growing delay.
10. End-to-end latency measured by playing a click into a loopback and cross-correlating: report it; target < 300 ms (anonymized audio of a click may be unclear, so use a speech burst and envelope correlation).
11. `voicemask_mic` appears in Chrome's microphone list and in Meet.
12. **Listen test**: stream 20 real utterances and compare with the notebook's batch output for the same voice. Differences past 2.56 s matter most (see section 12).

Call-app settings to document: select VoiceMask Microphone; try with noise suppression / "studio" audio processing turned off, since it can distort synthetic speech; use headphones.

## 11. Milestones (finish and demonstrate each before the next)
1. Export the real checkpoint; golden and equivalence tests pass.
2. `process` (wav → wav) and `bench` on the laptop. **Stop and report** if p95 > block duration.
3. Linux virtual mic + `run` in CLI; verify in Meet.
4. Robustness: buffering, drift, fail-safe, cleanup.
5. Web UI, calibration, `.pt` upload.
6. Windows/macOS backends.

If milestone 2 fails: try thread counts, then GPU/OpenVINO provider, then moving feature extraction into a separate graph with fewer ops, then int8 dynamic quantization of the encoder MatMuls only (accept only after a listen test). If still too slow, the model must shrink.

## 12. Known model-side risks and v7 recommendations (for the model owner, not the pipeline coder)
1. **Attention history differs from training.** Training uses 2.56 s clips with unlimited causal attention. A rolling cache of 127 frames per layer lets deeper layers reach further back than anything seen in training. Fix: train with a banded causal mask (for example 64 or 128 past frames) on clips of 6-8 s, and use the same number as the cache size. Then streaming equals training at any length.
2. **Long-stream behaviour is untested.** The notebook's equivalence test uses 2.56 s clips, which never slide the window. Add a 30-60 s evaluation. Its engine also restarts `CausalEMANorm` from the prior at each window start, while the supplied step keeps it running, so the two differ after 2.56 s. Compare both by ear and by metrics on long audio.
3. Running pitch statistics and loudness peak evolve for longer than in training; longer training clips help here too.
4. Training data is clean read speech. Add microphone noise, level and reverb augmentation.
5. Add an export cell at the end of each notebook version that writes the `.vcbundle`, with the parity check, so a non-exportable change is caught on Kaggle.
6. Save `PSEUDO_MIX_K`, `SOURCE_COS_MAX`, `POOL_COS_MAX` in the inference config.
7. The inference `.pt` is only written when `EVALUATION_ONLY=False`.
8. The v6 saved results show streamed vs whole-clip at 21.6 dB mean (11.9 min) with 16 frames of vocoder context; the notebook attributes this to that context. Cache the vocoder in the notebook engine too.
9. Choose lookaheads that are multiples of the intended chunk (for example VOC_LOOKAHEAD_FRAMES = 4 or 0 for 80 ms blocks).

## 13. Definition of done
Loading the user's `.pt` on Linux produces a working "VoiceMask Microphone" usable in Google Meet; tests 1-11 pass; a new architecture requires only a new exporter file; README covers install, use, limits (latency, privacy gap in section 5) and cleanup.
