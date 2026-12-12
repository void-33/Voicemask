from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "voicemask_reference_code"
sys.path.insert(0, str(REFERENCE))


def _batch_feature(value: torch.Tensor | float) -> torch.Tensor | float:
    if not torch.is_tensor(value):
        return value
    return value[:, None] if value.dim() == 1 else value


def _target_contour(
    source_pitch: torch.Tensor,
    source_mean: torch.Tensor,
    source_std: torch.Tensor,
    target_mean: float,
    target_std: float,
) -> torch.Tensor:
    return _batch_feature(target_mean) + _batch_feature(target_std) * (
        source_pitch - _batch_feature(source_mean)
    ) / _batch_feature(source_std)


def _pitch_inputs(
    source_pitch: torch.Tensor,
    voiced: torch.Tensor,
    energy: torch.Tensor,
    config: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.stack(
        [
            (source_pitch - float(config["LOGF0_REF"])) / float(config["LOGF0_SCALE"]),
            voiced,
            energy / 20.0,
        ],
        1,
    )
    gate = ((energy + 50.0) / 30.0).clamp(0, 1)
    hz = torch.exp(source_pitch).clamp(
        float(config["F0_MIN"]) * 0.5, float(config["F0_MAX"]) * 2
    ) * (voiced > 0)
    return features, hz, gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=ROOT / "test-artifacts" / "TEST_ONLY_random_v6_2_weights.pt",
    )
    parser.add_argument("--chunk", type=int, default=2)
    args = parser.parse_args()
    import nbmodel
    from export_rt_v6 import load_models, make_voices
    from stream_rt_v6 import HOP, StreamingStep

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    encoder, adapter, decoder = load_models(checkpoint)
    voices = make_voices(checkpoint)
    voice = 0
    speaker = torch.from_numpy(voices["emb"][voice : voice + 1])
    target_mu = torch.from_numpy(voices["mu"][voice : voice + 1])
    target_sd = torch.from_numpy(voices["sd"][voice : voice + 1])
    step = StreamingStep(
        encoder,
        adapter,
        decoder,
        config["LOGF0_REF"],
        config["LOGF0_SCALE"],
        chunk=args.chunk,
        context=config["STREAM_WINDOW_FRAMES"],
        pitch_lookahead=config["PITCH_LOOKAHEAD_FRAMES"],
    ).eval()

    sample_count = config["SAMPLE_RATE"] * 2
    time_axis = np.arange(sample_count, dtype=np.float32) / config["SAMPLE_RATE"]
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 2.7 * time_axis) ** 2
    audio = envelope * (
        0.14 * np.sin(2 * np.pi * 137.0 * time_axis)
        + 0.06 * np.sin(2 * np.pi * 274.0 * time_axis)
        + 0.015 * np.sin(2 * np.pi * 391.0 * time_axis)
    )
    audio = torch.from_numpy(audio.astype(np.float32)).reshape(1, -1)

    with torch.no_grad():
        features, _ = nbmodel.causal_features(audio)
        features = {
            key: nbmodel.ahead(value, config["PITCH_LOOKAHEAD_FRAMES"])
            for key, value in features.items()
        }
        source_pitch = _target_contour(
            features["lf"],
            features["mu"],
            features["sd"],
            float(target_mu[0]),
            float(target_sd[0]),
        )
        pitch_features, hz, gate = _pitch_inputs(
            source_pitch, features["vuv"], features["en"], config
        )
        excitation, _ = decoder.src(
            hz, features["vuv"], gate, deterministic=True
        )
        reference = decoder(
            adapter(encoder(audio), speaker),
            speaker,
            pitch_features,
            hz,
            features["vuv"],
            gate,
            e=excitation,
        ).float()
        if config["USE_OUTPUT_GATE"]:
            reference = nbmodel.apply_out_gate(reference, features["en"])
        reference_np = reference[0].cpu().numpy()

        state = step.init_states()
        streamed = []
        block_size = step.C * HOP
        for start in range(0, sample_count, block_size):
            block = audio[:, start : start + block_size]
            output = step(
                block,
                torch.zeros_like(block),
                speaker,
                target_mu,
                target_sd,
                torch.ones(1),
                *state,
            )
            streamed.append(output[0][0].cpu().numpy())
            state = list(output[1:])
    streamed_np = np.concatenate(streamed)
    delay = step.delay_frames * HOP
    ignored_tail = delay
    usable = min(len(reference_np), len(streamed_np) - delay - ignored_tail)
    if usable <= 0:
        raise RuntimeError("Not enough samples remain after applying the specified alignment")
    reference_aligned = reference_np[:usable]
    stream_aligned = streamed_np[delay : delay + usable]
    error = reference_aligned - stream_aligned
    snr_db = 10 * math.log10(
        float(np.sum(reference_aligned**2))
        / max(float(np.sum(error**2)), np.finfo(np.float64).tiny)
    )
    print(
        f"Checkpoint {args.checkpoint.name}, chunk {step.C}, "
        f"delay {step.delay_frames * HOP} samples: SNR {snr_db:.2f} dB "
        f"over {usable / config['SAMPLE_RATE']:.3f} s; threshold 40 dB"
    )
    if snr_db < 40.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
