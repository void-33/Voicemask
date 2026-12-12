from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "voicemask_reference_code"
sys.path.insert(0, str(REFERENCE))


def _read_bundle(bundle_path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        with np.load(io.BytesIO(archive.read("voices.npz")), allow_pickle=False) as data:
            voices = {key: data[key].copy() for key in data.files}
    return manifest, voices


def _source_embedding(audio: np.ndarray) -> np.ndarray:
    try:
        import torch
        import torch.nn.functional as functional
        import huggingface_hub
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            setattr(torchaudio, "list_audio_backends", lambda: ["ffmpeg"])
        download = huggingface_hub.hf_hub_download

        def speechbrain_compatible_download(*args: object, **kwargs: object) -> str:
            if "use_auth_token" in kwargs:
                legacy_token = kwargs.pop("use_auth_token")
                if "token" not in kwargs:
                    kwargs["token"] = legacy_token
            return download(*args, **kwargs)

        huggingface_hub.hf_hub_download = speechbrain_compatible_download
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            "Voice enrollment dependencies are missing. Install with "
            "`uv sync --extra export --extra enroll`."
        ) from exc

    cache_dir = Path.home() / ".cache" / "voicemask" / "pretrained_ecapa"
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache_dir),
        run_opts={"device": "cpu"},
    )
    classifier.mods.eval()
    waveform = torch.from_numpy(audio.copy()).float().unsqueeze(0)
    lengths = torch.ones(waveform.size(0))
    with torch.no_grad():
        features = classifier.mods.mean_var_norm(
            classifier.mods.compute_features(waveform),
            lengths,
        )
        raw_embedding = classifier.mods.embedding_model(features, lengths).squeeze(1)
        embedding = functional.normalize(raw_embedding.float(), dim=-1)[0]
    return embedding.cpu().numpy().astype(np.float32)


def _source_pitch(audio: np.ndarray, manifest: dict[str, object]) -> float:
    import torch
    import nbmodel

    metadata = manifest["voice_meta"]
    assert isinstance(metadata, dict)
    for key, name in (
        ("f0_min", "F0_MIN"),
        ("f0_max", "F0_MAX"),
        ("yin_threshold", "YIN_THRESHOLD"),
        ("f0_prior_hz", "F0_PRIOR_HZ"),
        ("f0_prior_sd", "F0_PRIOR_SD"),
        ("stat_decay", "STAT_DECAY"),
        ("stat_n0_mean", "STAT_N0_MEAN"),
        ("stat_n0_var", "STAT_N0_VAR"),
        ("en_decay_db", "EN_DECAY_DB"),
        ("en_init_db", "EN_INIT_DB"),
        ("rms_peak_decay", "RMS_PEAK_DECAY"),
    ):
        if key in metadata:
            setattr(nbmodel, name, metadata[key])
    hop = int(nbmodel.FRAME_HOP)
    usable = audio.size // hop * hop
    if usable < int(manifest["sample_rate_in"]):
        raise ValueError("Enrollment speech must contain at least one second of audio")
    values = torch.from_numpy(audio[:usable].copy()).float().unsqueeze(0)
    features, _ = nbmodel.causal_features(values)
    voiced = features["vuv"][0] > 0
    if not bool(voiced.any()):
        raise ValueError("No voiced speech was detected; record again in a quiet place")
    source_mean = features["mu"][0, voiced][-1]
    return float(source_mean.item())


def _passing_voices(
    manifest: dict[str, object],
    voices: dict[str, np.ndarray],
    source_embedding: np.ndarray,
    source_mu: float,
) -> dict[str, np.ndarray]:
    required = {"train_emb", "train_mu", "train_sd", "train_group"}
    if not required.issubset(voices):
        raise ValueError(
            "This bundle does not contain the training-speaker pool needed for safe enrollment. "
            "Load the original .pt checkpoint to export an enrollment-capable bundle."
        )

    metadata = manifest["voice_meta"]
    assert isinstance(metadata, dict)
    train_emb = np.asarray(voices["train_emb"], dtype=np.float32)
    train_emb /= np.maximum(np.linalg.norm(train_emb, axis=1, keepdims=True), 1e-8)
    train_mu = np.asarray(voices["train_mu"], dtype=np.float32)
    train_sd = np.asarray(voices["train_sd"], dtype=np.float32)
    train_group = np.asarray(voices["train_group"])
    split = float(metadata["pitch_split_logf0"])
    min_shift = float(metadata["min_pitch_shift_st"])
    source_cos_max = float(metadata["source_cos_max"])
    pool_cos_max = float(metadata["pool_cos_max"])
    mix_min, mix_max = (int(value) for value in metadata["pseudo_mix_k"])
    policy = str(metadata.get("pitch_policy", "same_gender"))
    if policy not in {"same_gender", "any"}:
        raise ValueError(f"Unsupported notebook pitch policy: {policy}")

    source_group = int(source_mu > split)
    pool = np.arange(len(train_mu)) if policy == "any" else np.flatnonzero(train_group == source_group)
    if len(pool) < 2:
        pool = np.arange(len(train_mu))
    rng = np.random.RandomState()
    accepted: list[tuple[np.ndarray, float, float, int, float, float, float]] = []
    attempts = 0
    while len(accepted) < 32 and attempts < 50_000:
        attempts += 1
        count = min(int(rng.randint(mix_min, mix_max + 1)), len(pool))
        indices = rng.choice(pool, size=count, replace=False)
        weights = rng.dirichlet(np.ones(len(indices)))
        candidate = (weights[:, None] * train_emb[indices]).sum(0)
        candidate /= np.linalg.norm(candidate) + 1e-8
        mean = float((weights * train_mu[indices]).sum())
        deviation = float((weights * train_sd[indices]).sum())
        cosine_source = float(candidate @ source_embedding)
        cosine_pool = float((train_emb @ candidate).max())
        shift = float(12.0 / np.log(2.0) * (mean - source_mu))
        passes = (
            cosine_source < source_cos_max
            and cosine_pool < pool_cos_max
            and abs(shift) >= min_shift
            and (policy != "same_gender" or int(mean > split) == source_group)
        )
        if passes:
            accepted.append(
                (candidate.astype(np.float32), mean, deviation, int(mean > split),
                 cosine_source, cosine_pool, shift)
            )
    if not accepted:
        raise RuntimeError(
            "No pseudo-speaker candidate passed the notebook's source-cosine, pool-cosine, "
            "pitch-shift, and pitch-group rules after 50000 attempts. No voice was selected."
        )
    return {
        "emb": np.stack([item[0] for item in accepted]),
        "mu": np.asarray([item[1] for item in accepted], dtype=np.float32),
        "sd": np.asarray([item[2] for item in accepted], dtype=np.float32),
        "group": np.asarray([item[3] for item in accepted], dtype=np.int64),
        "cos_src": np.asarray([item[4] for item in accepted], dtype=np.float32),
        "cos_pool": np.asarray([item[5] for item in accepted], dtype=np.float32),
        "shift_st": np.asarray([item[6] for item in accepted], dtype=np.float32),
        "source_emb": source_embedding,
        "source_mu": np.asarray(source_mu, dtype=np.float32),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    notebook = ROOT / "realtime-v6_2_lookahead.ipynb"
    if not notebook.is_file():
        raise FileNotFoundError(f"Notebook source for v6.2 enrollment is missing: {notebook}")
    subprocess.run(
        [sys.executable, str(REFERENCE / "extract_nbmodel.py"), str(notebook)],
        cwd=REFERENCE,
        check=True,
    )
    manifest, voices = _read_bundle(args.bundle)
    sample_rate = int(manifest["sample_rate_in"])
    if sample_rate != 16_000:
        raise ValueError("Notebook ECAPA enrollment requires 16 kHz audio")
    raw_audio = sys.stdin.buffer.read()
    if len(raw_audio) % np.dtype("<f4").itemsize:
        raise ValueError("Enrollment audio stream is not aligned float32 data")
    audio = np.frombuffer(raw_audio, dtype="<f4").astype(np.float32, copy=True)
    if audio.size < sample_rate * 19 or not np.isfinite(audio).all():
        raise ValueError("Enrollment input must contain about 20 seconds of finite audio")
    source_embedding = _source_embedding(audio)
    source_mu = _source_pitch(audio, manifest)
    accepted = _passing_voices(manifest, voices, source_embedding, source_mu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **accepted)
    print(f"Enrollment accepted {len(accepted['mu'])} voices using notebook thresholds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
