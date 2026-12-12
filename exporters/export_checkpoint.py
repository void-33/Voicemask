from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Callable


def _export_v6(
    checkpoint: Path,
    output: Path,
    chunk: int,
    *,
    trust_unsafe_checkpoint: bool,
) -> None:
    from .rt_v6_causal import export

    export(
        checkpoint,
        output,
        chunk,
        trust_unsafe_checkpoint=trust_unsafe_checkpoint,
    )


EXPORTERS: dict[str, Callable[..., None]] = {
    "rt_v6_causal": _export_v6,
}


def _checkpoint_arch(path: Path, trust_unsafe_checkpoint: bool) -> str:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if not trust_unsafe_checkpoint:
            raise ValueError(
                "Safe weights-only loading failed. Only load checkpoints you trained or trust. "
                "To continue, explicitly confirm that warning and retry."
            ) from exc
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    arch = checkpoint.get("arch") if isinstance(checkpoint, dict) else None
    if not isinstance(arch, str) or not arch:
        raise ValueError("Checkpoint does not contain a valid 'arch' string")
    return arch


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and export a registered VoiceMask checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--trust-unsafe-checkpoint", action="store_true")
    args = parser.parse_args()

    arch = _checkpoint_arch(args.checkpoint, args.trust_unsafe_checkpoint)
    exporter = EXPORTERS.get(arch)
    if exporter is None:
        raise SystemExit(
            f"No exporter is registered for architecture {arch!r}; an exporter is needed for {arch}."
        )
    exporter(
        args.checkpoint,
        args.output,
        args.chunk,
        trust_unsafe_checkpoint=args.trust_unsafe_checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
