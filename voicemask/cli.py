from __future__ import annotations

import argparse
import logging
import signal
import threading
from pathlib import Path
from typing import Sequence

from .bundle import Bundle
from .engine import Engine, benchmark, process_wav, run_golden_selftest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voicemask")
    commands = parser.add_subparsers(dest="command", required=True)

    export_parser = commands.add_parser("export", help="Export a trusted model checkpoint")
    export_parser.add_argument("checkpoint", type=Path)
    export_parser.add_argument("-o", "--output", type=Path, required=True)
    export_parser.add_argument("--chunk", type=int, default=0)
    export_parser.add_argument("--trust-unsafe-checkpoint", action="store_true")

    selftest_parser = commands.add_parser("selftest", help="Validate and run a bundle golden test")
    selftest_parser.add_argument("bundle", type=Path)

    process_parser = commands.add_parser("process", help="Process an input WAV file")
    process_parser.add_argument("bundle", type=Path)
    process_parser.add_argument("input", type=Path)
    process_parser.add_argument("output", type=Path)
    process_parser.add_argument("--voice", type=int, default=0)
    process_parser.add_argument("--threads", type=int, default=1)

    bench_parser = commands.add_parser("bench", help="Benchmark ONNX Runtime block times")
    bench_parser.add_argument("bundle", type=Path)
    bench_parser.add_argument("--threads", default="1,2,4,6")
    bench_parser.add_argument("--iterations", type=int, default=100)
    bench_parser.add_argument("--provider", default="CPUExecutionProvider")
    bench_parser.add_argument("--spinning", choices=("on", "off"))

    commands.add_parser("devices", help="List local microphone sources")
    commands.add_parser("cleanup", help="Remove VoiceMask virtual audio devices")

    run_parser = commands.add_parser("run", help="Run anonymization to a VoiceMask virtual microphone")
    run_parser.add_argument("bundle", type=Path)
    run_parser.add_argument("--mic")
    run_parser.add_argument("--voice", type=int, default=0)
    run_parser.add_argument("--threads", type=int, default=8)
    run_parser.add_argument("--spinning", choices=("on", "off"), default="off")
    run_parser.add_argument("--gate-threshold-dbfs", type=float, default=-44.0)
    run_parser.add_argument("--disable-input-gate", action="store_true")
    run_parser.add_argument("--output-gain-db", type=float, default=0.0)
    run_parser.add_argument("--limiter-ceiling-dbfs", type=float, default=-1.0)
    run_parser.add_argument("--model-gate-off", action="store_true")
    run_parser.add_argument("--ui-port", type=int, default=8765)
    run_parser.add_argument("--no-ui", action="store_true")
    ui_parser = commands.add_parser("ui", help="Open the loopback VoiceMask control application")
    ui_parser.add_argument("--port", type=int, default=8765)
    ui_parser.add_argument("--threads", type=int, default=8)
    ui_parser.add_argument("--spinning", choices=("on", "off"), default="off")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "devices":
        from .audio import PulseAudioBackend

        default = PulseAudioBackend().default_input()
        print(f"Default microphone: {default}")
        for source in PulseAudioBackend.list_inputs():
            print(f"{'*' if source == default else ' '} {source}")
        return 0
    if args.command == "cleanup":
        from .audio import PulseAudioBackend

        PulseAudioBackend().cleanup()
        print("VoiceMask virtual audio modules cleaned up.")
        return 0
    if args.command == "run":
        from .audio import PulseAudioBackend
        from .live import LivePipeline
        from .ui import ControlServer

        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        bundle = Bundle.load(args.bundle)
        backend = PulseAudioBackend()
        mic = args.mic or backend.default_input()
        if mic == "voicemask_mic" or mic.endswith(".monitor"):
            raise SystemExit("Select a physical microphone, not VoiceMask or a monitor source.")
        pipeline = LivePipeline(
            bundle,
            backend,
            input_name=mic,
            threads=args.threads,
            allow_spinning=None if args.spinning is None else args.spinning == "on",
            voice_index=args.voice,
            gate_threshold_dbfs=args.gate_threshold_dbfs,
            gate_enabled=not args.disable_input_gate,
            output_gain_db=args.output_gain_db,
            limiter_ceiling_dbfs=args.limiter_ceiling_dbfs,
            model_output_gate=not args.model_gate_off,
        )
        control_server = None
        if not args.no_ui:
            control_server = ControlServer(pipeline, port=args.ui_port)
            control_server.start()
            print(f"Live controls: {control_server.origin}")
        print("VoiceMask is running. Press Ctrl+C to stop; system audio defaults are unchanged.")
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda _signum, _frame: pipeline.stop())
        try:
            stats = pipeline.run()
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
            if control_server is not None:
                control_server.stop()
        print(
            f"p50={stats.p50_ms:.3f} ms p95={stats.p95_ms:.3f} ms "
            f"max={stats.max_ms:.3f} ms RTF={stats.real_time_factor:.3f} "
            f"underruns={stats.underruns} input_dropped={stats.input_dropped_blocks} "
            f"output_dropped={stats.output_dropped_blocks} "
            f"drift_dropped_samples={stats.drift_dropped_samples} "
            f"buffer_added_latency={stats.added_buffer_latency_ms:.3f} ms"
        )
        return 0
    if args.command == "ui":
        from .app import RuntimeController
        from .audio import PulseAudioBackend
        from .ui import ControlServer

        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        backend = PulseAudioBackend()
        backend.cleanup()
        controller = RuntimeController(
            threads=args.threads,
            allow_spinning=args.spinning == "on",
        )
        control_server = ControlServer(controller, port=args.port)
        stop_requested = threading.Event()
        previous_sigint = signal.getsignal(signal.SIGINT)
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, lambda _signum, _frame: stop_requested.set())
        signal.signal(signal.SIGTERM, lambda _signum, _frame: stop_requested.set())
        try:
            control_server.start()
            print(f"VoiceMask UI: {control_server.origin}")
            print("Press Ctrl+C to stop; power profile and system audio defaults are unchanged.")
            while not stop_requested.wait(0.25):
                if controller.state == "error":
                    logging.error("VoiceMask runtime stopped: %s", controller.error)
            controller.stop()
        finally:
            try:
                controller.stop()
            finally:
                control_server.stop()
                backend.cleanup()
                signal.signal(signal.SIGINT, previous_sigint)
                signal.signal(signal.SIGTERM, previous_sigterm)
        return 0
    if args.command == "export":
        from exporters.rt_v6_causal import export

        export(
            args.checkpoint,
            args.output,
            args.chunk,
            trust_unsafe_checkpoint=args.trust_unsafe_checkpoint,
        )
        return 0

    bundle = Bundle.load(args.bundle)
    if args.command == "selftest":
        max_error = run_golden_selftest(bundle)
        print(
            f"PASS: golden self-test; max abs error {max_error:.6g} "
            f"(tolerance {bundle.manifest['golden_tolerance']:.6g})"
        )
        return 0
    if args.command == "process":
        process_wav(
            bundle,
            args.input,
            args.output,
            voice_index=args.voice,
            threads=args.threads,
        )
        print(f"Wrote {args.output}")
        return 0
    if args.command == "bench":
        try:
            thread_counts = [int(value) for value in args.threads.split(",")]
        except ValueError as exc:
            raise SystemExit("--threads must be a comma-separated list of positive integers") from exc
        if not thread_counts or any(value <= 0 for value in thread_counts):
            raise SystemExit("--threads must be a comma-separated list of positive integers")
        results = benchmark(
            bundle,
            threads=thread_counts,
            iterations=args.iterations,
            provider=args.provider,
            allow_spinning=args.spinning == "on",
        )
        block_ms = (
            bundle.manifest["block_in"] / bundle.manifest["sample_rate_in"] * 1000.0
        )
        print(f"Block duration: {block_ms:.3f} ms; target p95 <= {0.7 * block_ms:.3f} ms")
        print("threads   p50 ms   p95 ms   max ms   p95 RTF   result")
        for thread_count, stats in results:
            status = "PASS" if stats.real_time_factor <= 0.7 else "FAIL"
            print(
                f"{thread_count:7d} {stats.p50_ms:8.3f} {stats.p95_ms:8.3f} "
                f"{stats.max_ms:8.3f} {stats.real_time_factor:9.3f}   {status}"
            )
        best = min(results, key=lambda row: row[1].p95_ms)
        print(f"Best p95: {best[1].p95_ms:.3f} ms at {best[0]} thread(s)")
        return 0 if best[1].real_time_factor <= 0.7 else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
