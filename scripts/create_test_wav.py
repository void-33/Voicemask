from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path("test-artifacts/TEST_ONLY_synthetic_input.wav"),
    )
    args = parser.parse_args()
    sample_rate = 16000
    time_axis = np.arange(sample_rate * 3, dtype=np.float32) / sample_rate
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * time_axis) ** 2
    audio = envelope * (
        0.18 * np.sin(2 * np.pi * 125.0 * time_axis)
        + 0.08 * np.sin(2 * np.pi * 250.0 * time_axis)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio.astype(np.float32), sample_rate, subtype="PCM_16")
    print(f"Wrote TEST-ONLY synthetic input audio: {args.output}")


if __name__ == "__main__":
    main()
