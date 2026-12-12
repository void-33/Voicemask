from __future__ import annotations

import json
import os
import subprocess
import fcntl
from pathlib import Path
from typing import IO

import numpy as np


_MODULES = {
    "sink": ("module-null-sink", "sink_name=voicemask_sink"),
    "source": ("module-remap-source", "source_name=voicemask_mic"),
}


class PulseAudioBackend:
    def __init__(self, *, state_path: Path | None = None) -> None:
        state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        self.state_path = state_path or state_home / "voicemask" / "virtual-mic.json"
        self.lock_path = self.state_path.with_suffix(".lock")
        self._lock_file: IO[str] | None = None
        self._capture: subprocess.Popen[bytes] | None = None
        self._playback: subprocess.Popen[bytes] | None = None
        self._capture_restarts = 0
        self._playback_restarts = 0
        self._input_name = ""
        self._sample_rate = 0
        self._output_rate = 0
        self._capture_block = 0
        self._playback_block = 0

    @staticmethod
    def _pactl(*args: str) -> str:
        try:
            result = subprocess.run(
                ["pactl", *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"pactl {' '.join(args)} failed: {exc}") from exc
        return result.stdout.strip()

    @staticmethod
    def list_inputs() -> list[str]:
        try:
            output = subprocess.run(
                ["pactl", "list", "short", "sources"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Could not list PulseAudio sources: {exc}") from exc
        return [line.split("\t")[1] for line in output.splitlines() if len(line.split("\t")) > 1]

    def default_input(self) -> str:
        return self._pactl("get-default-source")

    def _acquire_lock(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError("VoiceMask virtual microphone is already active") from exc

    def _release_lock(self) -> None:
        if self._lock_file is not None:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

    def create_virtual_mic(self) -> None:
        self._acquire_lock()
        loaded: list[dict[str, str]] = []
        try:
            self._unload_modules(self._owned_modules())
            sink_id = self._pactl(
                "load-module",
                "module-null-sink",
                "sink_name=voicemask_sink",
                "sink_properties=device.description=VoiceMask_Sink",
            )
            if not sink_id.isdigit():
                raise RuntimeError(f"Unexpected pactl module id: {sink_id!r}")
            loaded.append({"id": sink_id, "name": _MODULES["sink"][0]})
            self._write_state(loaded)
            source_id = self._pactl(
                "load-module",
                "module-remap-source",
                "master=voicemask_sink.monitor",
                "source_name=voicemask_mic",
                "source_properties=device.description=VoiceMask_Microphone",
            )
            if not source_id.isdigit():
                raise RuntimeError(f"Unexpected pactl module id: {source_id!r}")
            loaded.append({"id": source_id, "name": _MODULES["source"][0]})
            self._write_state(loaded)
        except Exception:
            try:
                self._unload_modules(loaded)
            finally:
                self._release_lock()
            raise

    def _write_state(self, modules: list[dict[str, str]]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"modules": modules}), encoding="utf-8")
        temporary.chmod(0o600)
        temporary.replace(self.state_path)

    def _read_state(self) -> list[dict[str, str]]:
        if not self.state_path.exists():
            return []
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            modules = data["modules"]
            if not isinstance(modules, list):
                raise ValueError("modules is not a list")
            for entry in modules:
                if (
                    not isinstance(entry, dict)
                    or not str(entry.get("id", "")).isdigit()
                    or entry.get("name") not in {name for name, _ in _MODULES.values()}
                ):
                    raise ValueError("invalid module entry")
            return modules
        except (OSError, KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"Invalid VoiceMask audio state file {self.state_path}: {exc}") from exc

    def _unload_modules(self, modules: list[dict[str, str]]) -> None:
        remaining = list(modules)
        try:
            loaded = self._pactl("list", "short", "modules")
        except RuntimeError:
            raise
        for entry in reversed(modules):
            row = next(
                (line.split("\t") for line in loaded.splitlines() if line.split("\t", 1)[0] == entry["id"]),
                None,
            )
            expected_module, expected_arg = next(
                value for value in _MODULES.values() if value[0] == entry["name"]
            )
            if (
                row is not None
                and len(row) > 2
                and row[1] == expected_module
                and expected_arg in row[2]
            ):
                self._pactl("unload-module", entry["id"])
            remaining.remove(entry)
            self._write_state(remaining) if remaining else self.state_path.unlink(missing_ok=True)

    def _owned_modules(self) -> list[dict[str, str]]:
        tracked = self._read_state()
        tracked_ids = {entry["id"] for entry in tracked}
        loaded = self._pactl("list", "short", "modules")
        for line in loaded.splitlines():
            fields = line.split("\t")
            if len(fields) < 3 or fields[0] in tracked_ids:
                continue
            for name, argument in _MODULES.values():
                if fields[1] == name and argument in fields[2]:
                    tracked.append({"id": fields[0], "name": name})
                    tracked_ids.add(fields[0])
        return tracked

    def cleanup(self) -> None:
        acquired_here = self._lock_file is None
        if acquired_here:
            self._acquire_lock()
        try:
            self._unload_modules(self._owned_modules())
        finally:
            self._release_lock()

    def open(
        self,
        input_name: str,
        sample_rate_in: int,
        sample_rate_out: int,
        block_in: int,
        block_out: int,
    ) -> None:
        if input_name == "voicemask_mic" or input_name.endswith(".monitor"):
            raise ValueError("VoiceMask microphone and monitor sources cannot be used as input")
        self._sample_rate = sample_rate_in
        self._output_rate = sample_rate_out
        self._capture_block = block_in
        self._playback_block = block_out
        self._input_name = input_name
        self._capture = self._start_capture(input_name)
        try:
            self._playback = self._start_playback()
        except Exception:
            self._stop_process(self._capture)
            self._capture = None
            raise

    def open_test_output(self, sample_rate: int, block_out: int) -> None:
        if self._lock_file is None:
            raise RuntimeError("Create the test virtual microphone before opening test playback")
        self._output_rate = sample_rate
        self._playback_block = block_out
        self._playback = self._start_playback()

    def _start_capture(self, input_name: str) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                [
                    "pacat",
                    "--record",
                    "--raw",
                    "--format=float32le",
                    "--channels=1",
                    f"--rate={self._sample_rate}",
                    "--latency-msec=20",
                    f"--device={input_name}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start microphone capture: {exc}") from exc

    def _start_playback(self) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                [
                    "pacat",
                    "--playback",
                    "--raw",
                    "--format=float32le",
                    "--channels=1",
                    f"--rate={self._output_rate}",
                    "--latency-msec=40",
                    "--device=voicemask_sink",
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start virtual-microphone playback: {exc}") from exc

    @staticmethod
    def _stop_process(process: subprocess.Popen[bytes] | None) -> None:
        if process is None:
            return
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    @staticmethod
    def _read_exact(stream: IO[bytes], count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            part = stream.read(count - len(chunks))
            if not part:
                raise EOFError("audio capture stream ended")
            chunks.extend(part)
        return bytes(chunks)

    def read(self) -> np.ndarray:
        while True:
            if self._capture is None or self._capture.stdout is None:
                raise RuntimeError("Microphone capture is not open")
            try:
                raw = self._read_exact(self._capture.stdout, self._capture_block * 4)
                return np.frombuffer(raw, dtype="<f4").copy()
            except (OSError, EOFError) as exc:
                if self._capture_restarts >= 1:
                    raise RuntimeError(f"Microphone capture failed after one restart: {exc}") from exc
                self._capture_restarts += 1
                self._stop_process(self._capture)
                self._capture = self._start_capture(self._input_name)

    def write(self, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype="<f4").reshape(-1)
        if values.size != self._playback_block:
            raise ValueError(f"Expected {self._playback_block} playback samples")
        while True:
            if self._playback is None or self._playback.stdin is None:
                raise RuntimeError("Virtual-microphone playback is not open")
            try:
                raw = memoryview(values).cast("B")
                offset = 0
                while offset < len(raw):
                    written = self._playback.stdin.write(raw[offset:])
                    if not written:
                        raise BrokenPipeError("playback pipe accepted zero bytes")
                    offset += written
                return
            except (OSError, BrokenPipeError) as exc:
                if self._playback_restarts >= 1:
                    raise RuntimeError(f"Virtual-microphone playback failed after one restart: {exc}") from exc
                self._playback_restarts += 1
                self._stop_process(self._playback)
                self._playback = self._start_playback()

    def close(self) -> None:
        self._stop_process(self._capture)
        self._stop_process(self._playback)
        self._capture = None
        self._playback = None
