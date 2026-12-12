from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from voicemask.bundle import Bundle
from voicemask.engine import Engine


ROOT = Path(__file__).resolve().parents[1]


def _power_state() -> dict[str, str]:
    result: dict[str, str] = {}
    for label, path in (
        ("ac_online", Path("/sys/class/power_supply/AC/online")),
        ("battery_status", Path("/sys/class/power_supply/BAT0/status")),
        ("battery_capacity", Path("/sys/class/power_supply/BAT0/capacity")),
    ):
        try:
            result[label] = path.read_text(encoding="utf-8").strip()
        except OSError:
            result[label] = "unavailable"
    try:
        result["power_profile"] = subprocess.check_output(
            ["powerprofilesctl", "get"], text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        result["power_profile"] = "unavailable"
    return result


def _cpu_frequencies_mhz() -> list[float]:
    frequencies = []
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            frequencies.append(int(path.read_text(encoding="utf-8")) / 1000)
        except (OSError, ValueError):
            continue
    return frequencies


def _temperatures_c() -> dict[str, float]:
    temperatures: dict[str, float] = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            kind = (zone / "type").read_text(encoding="utf-8").strip()
            value = int((zone / "temp").read_text(encoding="utf-8")) / 1000
        except (OSError, ValueError):
            continue
        if kind in {"x86_pkg_temp", "TCPU"}:
            temperatures[kind] = value
    return temperatures


def _environment_snapshot() -> dict[str, Any]:
    frequencies = _cpu_frequencies_mhz()
    return {
        **_power_state(),
        "cpu_freq_mhz_min": min(frequencies) if frequencies else None,
        "cpu_freq_mhz_max": max(frequencies) if frequencies else None,
        "cpu_freq_mhz_avg": (
            float(np.mean(frequencies)) if frequencies else None
        ),
        "temperatures_c": _temperatures_c(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _input_feed(engine: Engine) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    audio_rng = np.random.default_rng(20261205)
    for name, spec in engine.inputs.items():
        role = spec["role"]
        if role == "audio_in":
            size = math.prod(spec["shape"])
            rate = engine.bundle.manifest["sample_rate_in"]
            phase = np.arange(size, dtype=np.float32) / rate
            value = (0.18 * np.sin(2 * np.pi * 140 * phase)).astype(np.float32)
        elif role == "gaussian_noise":
            value = audio_rng.standard_normal(spec["shape"]).astype(np.float32)
        elif role == "voice":
            value = engine.bundle.voices[spec["key"]][0]
        else:
            value = np.asarray(spec["default"], dtype=np.float32)
        feed[name] = engine._shape_input(name, np.asarray(value))
    return feed


def _run_session_only(
    engine: Engine,
    iterations: int,
    *,
    profile_every: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    feed = _input_feed(engine)
    state_map = engine.state_values
    feed.update(state_map)
    elapsed_ms = np.empty(iterations, dtype=np.float64)
    telemetry = []
    state_outputs = engine.output_names[1:]
    for index in range(iterations):
        started = time.perf_counter_ns()
        result = engine.session.run(engine.output_names, feed)
        finished = time.perf_counter_ns()
        elapsed_ms[index] = (finished - started) / 1e6
        state_map = {
            state["in"]: value
            for state, value in zip(engine.states, result[1:], strict=True)
        }
        feed.update(state_map)
        if profile_every and (index + 1) % profile_every == 0:
            telemetry.append(
                {"block": index + 1, **_environment_snapshot()}
            )
        if len(result) != len(state_outputs) + 1:
            raise RuntimeError("Unexpected ONNX output count during benchmark")
    return elapsed_ms, telemetry


def _profile_operators(profile_path: Path) -> list[dict[str, Any]]:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    totals: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for event in events:
        if event.get("cat") != "Node" or event.get("ph") != "X":
            continue
        args = event.get("args", {})
        op_name = str(args.get("op_name") or event.get("name", "unknown"))
        provider = str(args.get("provider", "unknown"))
        key = (provider, op_name)
        totals[key] += float(event.get("dur", 0.0))
        counts[key] += 1
    return [
        {
            "provider": provider,
            "operator": name,
            "total_ms": total_us / 1000.0,
            "count": counts[(provider, name)],
            "mean_ms": total_us / counts[(provider, name)] / 1000.0,
        }
        for (provider, name), total_us in sorted(
            totals.items(), key=lambda item: item[1], reverse=True
        )
    ]


def _parse_provider_options(values: list[str]) -> dict[str, str]:
    options: dict[str, str] = {}
    for item in values:
        key, separator, value = item.partition("=")
        if not separator or not key or not value:
            raise ValueError(f"Invalid provider option {item!r}; expected KEY=VALUE")
        options[key] = value
    return options


def _benchmark_config(
    bundle_path: Path,
    threads: int,
    spinning: bool,
    iterations: int,
    *,
    provider: str = "CPUExecutionProvider",
    provider_options: dict[str, str] | None = None,
    profile_prefix: Path | None = None,
) -> dict[str, Any]:
    bundle = Bundle.load(bundle_path)
    if profile_prefix is not None:
        profile_prefix.parent.mkdir(parents=True, exist_ok=True)
        profile_prefix = profile_prefix.resolve()
    engine = Engine(
        bundle,
        threads=threads,
        provider=provider,
        provider_options=provider_options,
        seed=0,
        allow_spinning=spinning,
        enable_profiling=profile_prefix is not None,
        profile_file_prefix=str(profile_prefix) if profile_prefix else None,
    )
    engine.warmup()
    started_env = _environment_snapshot()
    times_ms, telemetry = _run_session_only(
        engine,
        iterations,
        profile_every=max(1, iterations // 10),
    )
    ended_env = _environment_snapshot()
    profile_path = (
        Path(engine.session.end_profiling()).resolve()
        if profile_prefix is not None
        else None
    )
    block_ms = (
        bundle.manifest["block_in"] / bundle.manifest["sample_rate_in"] * 1000.0
    )
    row: dict[str, Any] = {
        "bundle": bundle_path.name,
        "provider": provider,
        "session_providers": engine.session_providers,
        "block_ms": block_ms,
        "threads": threads,
        "spinning": spinning,
        "iterations": iterations,
        "timed_region": "session.run only; session load and warmup excluded",
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "max_ms": float(np.max(times_ms)),
        "p95_rtf": float(np.percentile(times_ms, 95) / block_ms),
        "target_p95_ms": block_ms * 0.7,
        "target_pass": bool(np.percentile(times_ms, 95) <= block_ms * 0.7),
        "environment_before": started_env,
        "environment_during": telemetry,
        "environment_after": ended_env,
    }
    if profile_path is not None:
        row["profile_path"] = str(profile_path)
        row["slow_operators"] = _profile_operators(profile_path)[:20]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--threads", default="1,2,4,6,8")
    parser.add_argument("--spinning", choices=("both", "on", "off"), default="both")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--provider-option", action="append", default=[])
    parser.add_argument("--profile-dir", type=Path, default=ROOT / "test-artifacts" / "ort-profiles")
    parser.add_argument("--profile-iterations", type=int, default=50)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "test-artifacts" / "diagnostic-bench.json")
    args = parser.parse_args()
    if args.iterations < 500:
        parser.error("--iterations must be at least 500")
    if args.profile_iterations <= 0:
        parser.error("--profile-iterations must be positive")
    try:
        thread_counts = [int(value) for value in args.threads.split(",")]
    except ValueError:
        parser.error("--threads must be comma-separated positive integers")
    if any(value <= 0 for value in thread_counts):
        parser.error("--threads must be comma-separated positive integers")
    try:
        provider_options = _parse_provider_options(args.provider_option)
    except ValueError as exc:
        parser.error(str(exc))

    spins = {"on": True, "off": False} if args.spinning == "both" else {
        args.spinning: args.spinning == "on"
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.profile_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for bundle_path in args.bundles:
        for thread_count in thread_counts:
            for spin_name, allow_spinning in spins.items():
                print(
                    f"RUN {bundle_path.name} threads={thread_count} "
                    f"provider={args.provider} spinning={spin_name} blocks={args.iterations}",
                    flush=True,
                )
                rows.append(
                    _benchmark_config(
                        bundle_path,
                        thread_count,
                        allow_spinning,
                        args.iterations,
                        provider=args.provider,
                        provider_options=provider_options,
                    )
                )
        if not args.skip_profile:
            profile_threads = max(thread_counts)
            profile_spinning = spins.get("off", True)
            profile_prefix = args.profile_dir / (
                f"{bundle_path.stem}_{args.provider}_threads{profile_threads}_"
                f"spinning_{'on' if profile_spinning else 'off'}"
            )
            print(
                f"PROFILE {bundle_path.name} provider={args.provider} "
                f"threads={profile_threads} spinning="
                f"{'on' if profile_spinning else 'off'} blocks={args.profile_iterations}",
                flush=True,
            )
            rows.append(
                _benchmark_config(
                    bundle_path,
                    profile_threads,
                    profile_spinning,
                    args.profile_iterations,
                    provider=args.provider,
                    provider_options=provider_options,
                    profile_prefix=profile_prefix,
                )
            )
            print("Slowest profiled operators:")
            for operator in rows[-1]["slow_operators"]:
                print(
                    f"  {operator['operator']}: total={operator['total_ms']:.3f} ms "
                    f"provider={operator['provider']} mean={operator['mean_ms']:.4f} ms "
                    f"count={operator['count']}"
                )

    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        if "slow_operators" in row:
            continue
        print(
            f"{row['bundle']} provider={row['provider']} threads={row['threads']} spinning="
            f"{'on' if row['spinning'] else 'off'}: "
            f"p50={row['p50_ms']:.3f} p95={row['p95_ms']:.3f} "
            f"max={row['max_ms']:.3f} ms RTF={row['p95_rtf']:.3f}"
        )
    print(f"Saved diagnostics to {args.output}")


if __name__ == "__main__":
    main()
