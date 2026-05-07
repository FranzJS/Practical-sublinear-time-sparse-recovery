#!/usr/bin/env python3
from __future__ import annotations

"""Run all computations promised by the revised manuscript benchmark.

The umbrella runner does not implement recovery itself. It orchestrates the
phase-specific executable wrappers, streams their progress by default, and writes
one top-level plan, progress file, and phase log directory.
"""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "code/python"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/revised-manuscript-benchmark"
FISCHER_SCRIPT = PYTHON_ROOT / "run_fischer2025_full_manuscript_benchmark.py"
BASELINE_SCRIPT = PYTHON_ROOT / "run_gaussian_cosamp_baseline_benchmark.py"


@dataclass(frozen=True)
class PhaseSpec:
    phase_id: str
    description: str
    command: list[str]
    output_dir: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def prepare_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "output": output_dir,
        "data": output_dir / "data",
        "logs": output_dir / "logs",
        "phases": output_dir / "phases",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def jsonable_args(args: argparse.Namespace) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def command_with_overrides(command: list[str], overrides: dict[str, str]) -> list[str]:
    output: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token in overrides:
            index += 2
            continue
        output.append(token)
        index += 1
    for option, value in overrides.items():
        output.extend([option, value])
    return output


def build_phases(args: argparse.Namespace, paths: dict[str, Path]) -> list[PhaseSpec]:
    python = sys.executable
    phase_root = paths["phases"]
    force_build = (args.force_build or not args.reuse_build) and not args.skip_build

    fischer_output = phase_root / "fischer2025-full-manuscript"
    fischer_cmd = [
        python,
        str(FISCHER_SCRIPT),
        "--output-dir",
        str(fischer_output),
        "--jobs",
        str(args.jobs),
        "--main-trials",
        str(args.main_trials),
        "--diagnostic-trials",
        str(args.diagnostic_trials),
        "--sections",
        args.fischer_sections,
        "--progress-interval",
        str(args.progress_interval),
    ]
    if args.override_trials is not None:
        fischer_cmd.extend(["--override-trials", str(args.override_trials)])
    if args.chunk_size is not None:
        fischer_cmd.extend(["--chunk-size", str(args.chunk_size)])
    if force_build:
        fischer_cmd.append("--force-build")
    if args.skip_build:
        fischer_cmd.append("--skip-build")

    baseline_output = phase_root / "gaussian-cosamp-full-support"
    baseline_cmd = [
        python,
        str(BASELINE_SCRIPT),
        "--mode",
        "main-full-support",
        "--output-dir",
        str(baseline_output),
        "--n-values",
        "16384",
        "--k",
        "32",
        "--trials",
        str(args.baseline_trials),
        "--jobs",
        str(args.jobs),
        "--max-iters",
        str(args.cosamp_max_iters),
        "--early-stop-tol",
        str(args.cosamp_early_stop_tol),
        "--progress-interval",
        str(args.progress_interval),
        "--condition-chunk-size",
        str(args.baseline_condition_chunk_size),
        "--baseline-only",
    ]
    if force_build:
        baseline_cmd.append("--force-build")
    if args.skip_build:
        baseline_cmd.append("--skip-build")

    timing_output = phase_root / "gaussian-cosamp-runtime-scaling"
    timing_cmd = [
        python,
        str(BASELINE_SCRIPT),
        "--mode",
        "runtime-scaling",
        "--output-dir",
        str(timing_output),
        "--n-values",
        args.runtime_n_values,
        "--k",
        str(args.runtime_k),
        "--trials",
        str(args.runtime_trials),
        "--jobs",
        str(args.jobs),
        "--family",
        "g2-power-law-profile",
        "--family-parameter",
        str(args.runtime_family_parameter),
        "--noise",
        args.runtime_noise,
        "--rho",
        str(args.runtime_rho),
        "--max-iters",
        str(args.cosamp_max_iters),
        "--early-stop-tol",
        str(args.cosamp_early_stop_tol),
        "--progress-interval",
        str(args.progress_interval),
        "--condition-chunk-size",
        str(args.baseline_condition_chunk_size),
    ]
    if force_build:
        timing_cmd.append("--force-build")
    if args.skip_build:
        timing_cmd.append("--skip-build")

    phases = [
        PhaseSpec(
            "fischer2025-full-manuscript",
            "Fischer2025 main full-support tier, dimensionally hidden tier, c1 appendix tiers, and diagnostics.",
            fischer_cmd,
            fischer_output,
        ),
        PhaseSpec(
            "gaussian-cosamp-full-support",
            "Gaussian measurements plus CoSaMP on the full-support main benchmark families.",
            baseline_cmd,
            baseline_output,
        ),
        PhaseSpec(
            "gaussian-cosamp-runtime-scaling",
            "Fixed-k recovery-time scaling comparison between Gaussian--CoSaMP and Fischer2025 on g2.",
            timing_cmd,
            timing_output,
        ),
    ]

    if args.smoke:
        fischer_smoke = command_with_overrides(
            phases[0].command,
            {
                "--override-trials": "1",
                "--chunk-size": "2",
                "--stop-after-chunks": "1",
            },
        )
        baseline_smoke = command_with_overrides(
            phases[1].command,
            {
                "--n-values": "128,256",
                "--k": "4",
                "--trials": "1",
                "--max-iters": "2",
                "--condition-chunk-size": "384",
            },
        )
        timing_smoke = command_with_overrides(
            phases[2].command,
            {
                "--n-values": "128,256",
                "--k": "4",
                "--trials": "1",
                "--max-iters": "2",
                "--condition-chunk-size": "384",
            },
        )
        phases = [
            PhaseSpec(
                phases[0].phase_id,
                phases[0].description + " Smoke mode: one chunk only.",
                fischer_smoke,
                phases[0].output_dir,
            ),
            PhaseSpec(
                phases[1].phase_id,
                phases[1].description + " Smoke mode: tiny n grid.",
                baseline_smoke,
                phases[1].output_dir,
            ),
            PhaseSpec(
                phases[2].phase_id,
                phases[2].description + " Smoke mode: tiny n grid.",
                timing_smoke,
                phases[2].output_dir,
            ),
        ]

    if args.phases != "all":
        selected = set(args.phases.split(","))
        known = {phase.phase_id for phase in phases}
        if not selected <= known:
            raise ValueError(f"--phases must be all or a comma-separated subset of {', '.join(sorted(known))}")
        phases = [phase for phase in phases if phase.phase_id in selected]
    return phases


def progress_payload(phases: list[PhaseSpec], completed: list[str], running: str | None, started: float) -> dict[str, object]:
    return {
        "updated_utc": utc_now(),
        "completed_phases": completed,
        "running_phase": running,
        "total_phases": len(phases),
        "elapsed_seconds": time.monotonic() - started,
        "complete": len(completed) == len(phases),
    }


def print_phase_progress(payload: dict[str, object]) -> None:
    completed = len(payload["completed_phases"])
    total = int(payload["total_phases"])
    fraction = 0.0 if total == 0 else completed / total
    width = 24
    filled = int(round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    running = payload.get("running_phase")
    suffix = f" | running {running}" if running else ""
    print(f"[umbrella {bar}] {completed}/{total} phases ({100.0 * fraction:5.1f}%){suffix}", flush=True)


def run_phase(phase: PhaseSpec, paths: dict[str, Path], show_output: bool) -> int:
    stdout_path = paths["logs"] / f"{phase.phase_id}.stdout.log"
    stderr_path = paths["logs"] / f"{phase.phase_id}.stderr.log"
    with stdout_path.open("w") as stdout_log, stderr_path.open("w") as stderr_log:
        stdout_log.write("$ " + " ".join(phase.command) + "\n\n")
        stdout_log.flush()
        process = subprocess.Popen(
            phase.command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=stderr_log,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            stdout_log.write(line)
            stdout_log.flush()
            if show_output:
                print(line, end="")
        return process.wait()


def completed_phase_summary_path(paths: dict[str, Path], phase: PhaseSpec) -> Path:
    return paths["data"] / f"{phase.phase_id}.summary.json"


def phase_is_complete(paths: dict[str, Path], phase: PhaseSpec) -> bool:
    path = completed_phase_summary_path(paths, phase)
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return payload.get("return_code") == 0 and payload.get("command") == phase.command


def write_plan(paths: dict[str, Path], phases: list[PhaseSpec], args: argparse.Namespace) -> None:
    write_json(
        paths["data"] / "umbrella-plan.json",
        {
            "created_or_updated_utc": utc_now(),
            "description": "Umbrella benchmark for the revised practical sublinear-time sparse recovery manuscript.",
            "args": jsonable_args(args),
            "phases": [
                {
                    **asdict(phase),
                    "output_dir": str(phase.output_dir),
                }
                for phase in phases
            ],
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--main-trials", type=int, default=100)
    parser.add_argument("--diagnostic-trials", type=int, default=100)
    parser.add_argument("--baseline-trials", type=int, default=100)
    parser.add_argument("--baseline-condition-chunk-size", type=int, default=1)
    parser.add_argument("--runtime-trials", type=int, default=10)
    parser.add_argument("--runtime-n-values", default="256,512,1024,2048,4096,8192,16384,32768,65536")
    parser.add_argument("--runtime-k", type=int, default=32)
    parser.add_argument("--runtime-family-parameter", type=float, default=2.0)
    parser.add_argument("--runtime-noise", default="dense-gaussian")
    parser.add_argument("--runtime-rho", type=float, default=0.0)
    parser.add_argument("--cosamp-max-iters", type=int, default=10)
    parser.add_argument("--cosamp-early-stop-tol", type=float, default=1e-4)
    parser.add_argument("--fischer-sections", default="all")
    parser.add_argument("--override-trials", type=int, default=None, help="Pass a common trial override to the Fischer2025 phase.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Pass a chunk-size override to the Fischer2025 phase.")
    parser.add_argument("--phases", default="all")
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--force-build", action="store_true", help="Force C++ rebuilds before each phase. This is the default unless --reuse-build or --skip-build is set.")
    parser.add_argument("--reuse-build", action="store_true", help="Reuse existing C++ binaries when the phase wrapper considers them current.")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--quiet-child-output", action="store_true", help="Keep child phase stdout in logs instead of streaming it to the terminal.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run phases even if the same phase command already completed in this output directory.")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny end-to-end smoke plan.")
    parser.add_argument("--dry-run", action="store_true", help="Write and print the plan without running phases.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    paths = prepare_dirs(output_dir)
    phases = build_phases(args, paths)
    write_plan(paths, phases, args)

    print("[umbrella setup]")
    print(f"output_dir: {paths['output']}")
    print(f"phases: {len(phases)}")
    for phase in phases:
        print(f"- {phase.phase_id}: {phase.output_dir}")
    print()

    if args.dry_run:
        for phase in phases:
            print("$ " + " ".join(phase.command))
        print(f"\nPlan written to {paths['data'] / 'umbrella-plan.json'}")
        return 0

    completed: list[str] = []
    started = time.monotonic()
    for phase in phases:
        if not args.no_resume and phase_is_complete(paths, phase):
            completed.append(phase.phase_id)
            print(f"[umbrella resume] skipping completed phase: {phase.phase_id}", flush=True)
            payload = progress_payload(phases, completed, None, started)
            write_json(paths["data"] / "umbrella-progress.json", payload)
            print_phase_progress(payload)
            continue
        payload = progress_payload(phases, completed, phase.phase_id, started)
        write_json(paths["data"] / "umbrella-progress.json", payload)
        print_phase_progress(payload)
        phase_started = time.monotonic()
        return_code = run_phase(phase, paths, not args.quiet_child_output)
        phase_seconds = time.monotonic() - phase_started
        phase_summary = {
            "phase_id": phase.phase_id,
            "completed_utc": utc_now(),
            "return_code": return_code,
            "wall_time_seconds": phase_seconds,
            "output_dir": str(phase.output_dir),
            "command": phase.command,
        }
        write_json(completed_phase_summary_path(paths, phase), phase_summary)
        if return_code != 0:
            payload = progress_payload(phases, completed, phase.phase_id, started)
            write_json(paths["data"] / "umbrella-progress.json", payload)
            print(f"Phase failed: {phase.phase_id}; see {paths['logs'] / (phase.phase_id + '.stdout.log')} and {paths['logs'] / (phase.phase_id + '.stderr.log')}", file=sys.stderr)
            return return_code
        completed.append(phase.phase_id)

    payload = progress_payload(phases, completed, None, started)
    write_json(paths["data"] / "umbrella-progress.json", payload)
    print_phase_progress(payload)
    write_json(
        paths["data"] / "umbrella-summary.json",
        {
            "completed_utc": utc_now(),
            "wall_time_seconds": time.monotonic() - started,
            "completed_phases": completed,
            "output_dir": str(paths["output"]),
        },
    )
    print(f"Complete. Umbrella metadata is in {paths['data']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
