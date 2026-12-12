# Agent Instructions

Start here when working in this repository. The goal is to preserve the existing VoiceMask real-time audio pipeline while making its model/export layer support a collaborator's model architecture when needed.

## Read In This Order

1. [AGENT_HANDOFF.md](AGENT_HANDOFF.md): implementation map, v6/v6.2 architecture, current status, integration workflow, and validation rules.
2. [PIPELINE_SPEC.md](PIPELINE_SPEC.md): bundle contract, runtime requirements, privacy fail-safe, and acceptance criteria. It includes historical/planned material; confirm details against current source and artifact manifests.
3. [PLATFORM.md](PLATFORM.md): verified source-laptop environment and portability checks for the target system.
4. [README.md](README.md): install and current user workflow.

## Project Rules

- Preserve the user-facing audio pipeline: physical microphone in, processed audio only to the virtual microphone, silence on mute/error/overload. Never add raw-microphone bypass.
- Keep `voicemask/bundle.py`, `voicemask/engine.py`, and the live audio pipeline architecture-agnostic. Add an exporter adapter for a new model; change the shared runtime only for a demonstrated bundle-contract or cross-architecture requirement.
- Do not assume the collaborator's model is compatible with `rt_v6_causal`. Inspect its source, config, streaming semantics, and checkpoint schema first. The current v6 exporter is a reference implementation, not a universal model loader.
- Do not require or transfer the owner's `.pt` checkpoints, generated `.vcbundle` files, chunk variants, personal recordings, or enrollment profiles. They are not needed to design or implement a new exporter. Use the collaborator's own model assets only when needed for trusted export and real-model validation.
- Model weights do not replace model code. Do not load an untrusted pickle or execute untrusted model code; understand the source and licensing before integration.
- For streaming export, make every cache/state value explicit in the graph inputs/outputs, use static shapes, create deterministic golden vectors, and verify exported output against a trusted reference.
- Keep model-specific preprocessing, lookahead, state, and conditioning inside the exported graph wherever possible. Use manifest data rather than hardcoded model constants in the host runtime.
- Do not hide checkpoint/model incompatibilities with `strict=False`, relaxed tolerances, or weakened benchmark thresholds. Diagnose and document mismatches.
- Run focused tests after edits, then the existing suite. Validate CPU inference first; any alternate provider/backend is optional and must be measured on the target device.

See [AGENT_HANDOFF.md](AGENT_HANDOFF.md) for the architecture integration sequence and test commands.