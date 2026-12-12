from __future__ import annotations

import subprocess
import sys
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_REFERENCE = _ROOT / "voicemask_reference_code"
_NOTEBOOK = _ROOT / "realtime-v6_2_lookahead.ipynb"


def export(
    pt_path: str | Path,
    out_path: str | Path,
    chunk: int = 0,
    *,
    trust_unsafe_checkpoint: bool = False,
) -> None:
    checkpoint = Path(pt_path).expanduser().resolve()
    output = Path(out_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if not _NOTEBOOK.is_file():
        raise FileNotFoundError(f"Model notebook does not exist: {_NOTEBOOK}")
    if chunk < 0:
        raise ValueError("chunk must be zero (automatic) or a positive frame count")
    output.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "extract_nbmodel.py", str(_NOTEBOOK)],
        cwd=_REFERENCE,
        check=True,
    )
    command = [
        sys.executable,
        str(_REFERENCE / "export_rt_v6.py"),
        str(checkpoint),
        str(output),
        "--chunk",
        str(chunk),
    ]
    if trust_unsafe_checkpoint:
        command.append("--trust-unsafe-checkpoint")
    subprocess.run(command, cwd=_REFERENCE, check=True)
