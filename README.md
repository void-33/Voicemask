# VoiceMask

VoiceMask runs the anonymizer locally and exposes its processed output as a Linux virtual microphone. The live runtime uses ONNX Runtime and NumPy; checkpoint export and voice enrollment run in separate Python subprocesses.

## Handoff documents

- [Agent instructions](AGENT.md): start here for project rules and the context-document map.
- [Agent handoff](AGENT_HANDOFF.md): architecture, implementation status, extension points, and integration sequence.
- [Platform notes](PLATFORM.md): this laptop's verified environment and portability checks for a new Linux system.
- [Pipeline specification](PIPELINE_SPEC.md): detailed bundle contract, runtime design, constraints, and acceptance criteria.

## Install

Use Python 3.12 and `uv`:

```bash
uv sync --extra export --extra enroll --extra test
```

The enrollment extra installs SpeechBrain. Its ECAPA-TDNN weights are cached locally on first use; the 20-second enrollment recording is passed to a local subprocess and is not written to disk. VoiceMask stores the derived source embedding and accepted pseudo-voices under `~/.local/share/voicemask/models/`.

## First run

Start the loopback-only control app:

```bash
uv run voicemask ui
```

Open `http://127.0.0.1:8765`. Upload either a trained `.pt` checkpoint or a `.vcbundle`. For `.pt`, check the trust confirmation; VoiceMask tries safe weights-only loading first, then refuses unsafe pickle loading unless you explicitly accept the warning. Exported bundles are cached under `~/.local/share/voicemask/models/<checkpoint-sha256>.vcbundle`.

Choose a physical microphone and start VoiceMask. Before enrollment, it stays muted. With the call app closed or using another microphone, record about 20 seconds of speech using **Record 20 seconds and enroll**. VoiceMask calculates the source ECAPA embedding in a separate process and only enables voices passing the notebook's source-cosine (<0.65), training-pool-cosine (<0.9), minimum pitch-shift (3 semitones), and pitch-group rules. If none pass, enrollment reports failure and remains muted. Select one of the passing voices, then unmute.

The UI includes microphone and voice selection, input gain, input gate enable/threshold, three-second quiet calibration, model output gate, fixed output gain, level meters, block-time/RTF status, underruns, and dropped-block counts. Calibration must be done while quiet. Input gain is applied before clipping and gating.

To stop, click **Stop** or press Ctrl+C in the terminal. If a crash leaves audio modules behind:

```bash
uv run voicemask cleanup
```

Starting `voicemask ui` also removes stale VoiceMask virtual audio modules before opening the app. It never changes the default microphone or speaker.

## Google Meet

Select **VoiceMask_Microphone** in Meet after starting VoiceMask. Use headphones. Try Meet's noise suppression or studio processing off if it distorts the anonymized voice. The VoiceMask input gate is separate: calibrate in silence and lower its threshold if quiet syllables are cut off.

## Limits and privacy

- Current trained v6.2 chunk-4 algorithmic delay is **160 ms**; measured playback prefill adds about **90 ms**, before model compute and system I/O. End-to-end latency has not been measured.
- The last recorded AC benchmark was p95 **66.627 ms** for an 80 ms block (RTF **0.833**); the 56 ms target is **NOT MET**. Battery and long-call behavior are **UNTESTED**. Performance can be worse on battery or power-saver; VoiceMask warns but does not change power settings.
- The live path sends only anonymized model output to the virtual microphone. Mute, processing failures, and overload produce silence, never raw microphone audio. This is a prototype; do not rely on it for confidential conversations without independently checking the call route and application settings.
- Enrollment files contain a speaker embedding and accepted candidate metadata, not the raw recording. Protect the local cache like other biometric data.
- Existing `.vcbundle` files without the training-speaker pool cannot perform notebook-rule enrollment; upload the original trained `.pt` to create a bundle that includes that pool.
- The current exporter supports `rt_v6_causal` only. Other checkpoint architectures need a registered exporter. Windows/macOS, voice preview, self-monitor, and record-test are not implemented.

All model-quality, battery, long-call, measured-latency, and real-call acceptance tests not listed above as measured remain **UNTESTED**.
