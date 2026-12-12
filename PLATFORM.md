# Platform Notes

## Verified Development Laptop

Collected from the current source workspace on 2026-12-12:

| Component | Observed value |
|---|---|
| Distribution | Kubuntu desktop on Ubuntu 26.04.1 LTS (`/etc/os-release`) |
| KDE Plasma | 6.6.6 |
| Kernel | 7.0.0-44-generic, x86_64 |
| CPU | Intel Core i5-1135G7, 4 cores / 8 threads |
| GPU | NVIDIA GeForce MX350, driver 580.196.07 |
| System Python | 3.14.4 |
| Project Python | 3.12.15, selected through `.python-version` and `uv` |
| `uv` | 0.13.1 |
| Audio service | PipeWire 1.6.2 with PulseAudio protocol compatibility |
| Audio clients | `pactl` and `pacat` are installed |

The project environment uses Python 3.12.15 even though the machine's system Python is 3.14.4. Reproduce the pinned project environment with `uv`; do not change the system Python. `pyproject.toml` allows Python >=3.11, but the explicit `.python-version` is the known working setup.

## Porting To A New System

The application is currently Linux-specific at the audio-device layer. Before running on a different Linux distribution or laptop, the agent should:

- Check the OS, CPU architecture, Python available through `uv`, and whether locked dependencies install. Keep a project-managed Python environment.
- Check for a working user audio session and `pactl`/`pacat` (`pactl info`, `command -v pactl pacat`). The backend assumes PulseAudio protocol and the `module-null-sink` and `module-remap-source` modules. PipeWire must provide `pipewire-pulse`, or the system must run PulseAudio.
- Confirm the virtual source appears in `pactl list short sources`, is visible to the target call app, and can be selected without changing the system default device. Device names and permissions vary by machine/browser.
- If the target does not expose the PulseAudio client API or required modules, modify/add an audio backend behind the existing `AudioBackend` interface; do not add distribution-specific audio behavior to the ONNX engine.
- Run tests and CPU benchmark on the target hardware. Thread count, provider availability, thermal limits, power profile, and battery performance are machine-specific. The NVIDIA GPU on this source laptop is not evidence that CUDA ONNX Runtime is installed or faster.
- Use headphones for live route checks. Confirm mute and inference/audio failures produce silence at the virtual microphone.

For Arch Linux, likely system packages for this backend include `pipewire`, `pipewire-pulse`, `wireplumber`, `libpulse`, `uv`, and a Python installation. Verify package names and user service setup against the recipient's current Arch release. If Arch's system Python differs from 3.12, use `uv python install 3.12` before `uv sync`; avoid downgrading the system interpreter.

Useful checks on a new Linux machine:

```bash
uv python install 3.12
uv sync --extra export --extra enroll --extra test
uv run python --version
systemctl --user status pipewire pipewire-pulse wireplumber
pactl info
pactl list short sources
command -v pactl pacat
uv run voicemask devices
```

Do not assume every system uses PipeWire. If using native PulseAudio, verify the same modules and commands. Do not run desktop audio checks with `sudo`, which can hide the logged-in user's audio socket.