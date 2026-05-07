#!/usr/bin/env python3
from __future__ import annotations

"""Run the Gaussian--CoSaMP baseline benchmark through the native C++ runner."""

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_ROOT = REPO_ROOT / "code/cpp"
BENCHMARK_EXE = CPP_ROOT / "build/gaussian_cosamp_baseline_benchmark"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/gaussian-cosamp-baseline-benchmark"

DENSE_GAUSSIAN_NOISE = "dense-gaussian"
DENSE_STUDENT_T_NOISE = "dense-student-t"
SPARSE_PARETO_IMPULSES_NOISE = "sparse-pareto-impulses"
MULTISCALE_DYADIC_TAIL_FAMILY = "c3-multiscale-dyadic-tail"
HEAVY_TAIL_SHOULDER_FAMILY = "h1-heavy-tail-shoulder-guard-dust"
EXPONENTIAL_PROFILE_FAMILY = "g1-exponential-profile"
POWER_LAW_PROFILE_FAMILY = "g2-power-law-profile"


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    n: int
    k: int
    family: str
    family_parameter: float
    noise: str
    rho: float
    condition_index: int


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: str
    offset: int
    limit: int
    first_condition_id: str
    last_condition_id: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_files_for_build() -> list[Path]:
    roots = [CPP_ROOT / "apps", CPP_ROOT / "include", CPP_ROOT / "src"]
    files = [CPP_ROOT / "CMakeLists.txt"]
    for root in roots:
        if root.exists():
            files.extend(path for path in root.rglob("*") if path.is_file())
    return files


def benchmark_needs_build() -> bool:
    if not BENCHMARK_EXE.exists():
        return True
    exe_mtime = BENCHMARK_EXE.stat().st_mtime
    return any(path.stat().st_mtime > exe_mtime for path in source_files_for_build())


def ensure_benchmark_built(skip_build: bool, force_build: bool) -> None:
    if skip_build:
        if not BENCHMARK_EXE.exists():
            raise FileNotFoundError(f"missing benchmark executable: {BENCHMARK_EXE}")
        return
    missing_executable = not BENCHMARK_EXE.exists()
    if not force_build and not benchmark_needs_build():
        return
    subprocess.run(
        ["cmake", "-S", str(CPP_ROOT), "-B", str(CPP_ROOT / "build"), "-DCMAKE_BUILD_TYPE=Release"],
        cwd=REPO_ROOT,
        check=True,
    )
    build_command = ["cmake", "--build", str(CPP_ROOT / "build")]
    if force_build or missing_executable:
        build_command.append("--clean-first")
    build_command.append("-j")
    subprocess.run(build_command, cwd=REPO_ROOT, check=True)


def prepare_output_dir(output_dir: Path) -> dict[str, Path]:
    paths = {
        "output": output_dir,
        "data": output_dir / "data",
        "logs": output_dir / "logs",
        "chunks": output_dir / "chunks",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sanitize_double(value: float) -> str:
    return f"{value:.12g}".replace(".", "p").replace("-", "m")


def family_short_name(family: str) -> str:
    return {
        MULTISCALE_DYADIC_TAIL_FAMILY: "c3",
        HEAVY_TAIL_SHOULDER_FAMILY: "h1",
        EXPONENTIAL_PROFILE_FAMILY: "g1",
        POWER_LAW_PROFILE_FAMILY: "g2",
    }.get(family, family)


def noise_short_name(noise: str) -> str:
    return {
        DENSE_GAUSSIAN_NOISE: "gaussian",
        DENSE_STUDENT_T_NOISE: "student",
        SPARSE_PARETO_IMPULSES_NOISE: "pareto",
    }.get(noise, noise)


def condition_id(n: int, k: int, family: str, family_parameter: float, noise: str, rho: float) -> str:
    return f"full-n{n}-k{k}-{family_short_name(family)}-{sanitize_double(family_parameter)}-{noise_short_name(noise)}-rho{sanitize_double(rho)}"


def main_family_grid() -> list[tuple[str, float]]:
    families: list[tuple[str, float]] = []
    families.extend((MULTISCALE_DYADIC_TAIL_FAMILY, value) for value in (0.1, 0.2, 0.3, 0.4))
    families.extend((HEAVY_TAIL_SHOULDER_FAMILY, value) for value in (0.30, 0.35, 0.40, 0.45))
    families.extend((EXPONENTIAL_PROFILE_FAMILY, value) for value in (0.75, 1.0, 1.5, 2.0))
    families.extend((POWER_LAW_PROFILE_FAMILY, value) for value in (1.75, 2.0, 2.5, 3.0))
    return families


def build_conditions(args: argparse.Namespace) -> list[ConditionSpec]:
    conditions: list[ConditionSpec] = []
    if args.mode == "main-full-support":
        noises = (DENSE_GAUSSIAN_NOISE, DENSE_STUDENT_T_NOISE, SPARSE_PARETO_IMPULSES_NOISE)
        rho_grid = (0.0, 0.03, 0.1, 0.3)
        for n in parse_n_values(args.n_values):
            k = full_support_main_k(n) if args.k == 0 else args.k
            for family, parameter in main_family_grid():
                for noise in noises:
                    for rho in rho_grid:
                        conditions.append(
                            ConditionSpec(
                                condition_id(n, k, family, parameter, noise, rho),
                                n,
                                k,
                                family,
                                parameter,
                                noise,
                                rho,
                                len(conditions),
                            )
                        )
        return conditions

    for n in parse_n_values(args.n_values):
        conditions.append(
            ConditionSpec(
                condition_id(n, args.k, args.family, args.family_parameter, args.noise, args.rho),
                n,
                args.k,
                args.family,
                args.family_parameter,
                args.noise,
                args.rho,
                len(conditions),
            )
        )
    return conditions


def full_support_main_k(n: int) -> int:
    if n == 2**14:
        return 2**5
    return max(1, n // 1024)


def build_native_command(
    args: argparse.Namespace,
    csv_path: Path,
    summary_csv_path: Path,
    *,
    condition_offset: int | None = None,
    condition_limit: int | None = None,
) -> list[str]:
    command = [
        str(BENCHMARK_EXE),
        "--mode",
        args.mode,
        "--n-values",
        args.n_values,
        "--k",
        str(args.k),
        "--trials",
        str(args.trials),
        "--jobs",
        str(args.jobs),
        "--family",
        args.family,
        "--family-parameter",
        str(args.family_parameter),
        "--noise",
        args.noise,
        "--rho",
        str(args.rho),
        "--tail-repetitions",
        str(args.tail_repetitions),
        "--count-sketch-depth-multiplier",
        str(args.count_sketch_depth_multiplier),
        "--max-iters",
        str(args.max_iters),
        "--early-stop-tol",
        str(args.early_stop_tol),
        "--base-seed",
        str(args.base_seed),
        "--csv",
        str(csv_path),
        "--summary-csv",
        str(summary_csv_path),
    ]
    if condition_offset is not None:
        command.extend(["--condition-offset", str(condition_offset)])
    if condition_limit is not None:
        command.extend(["--condition-limit", str(condition_limit)])
    if args.include_fastcs:
        command.append("--include-fastcs")
    if args.quiet_native and args.no_progress:
        command.append("--quiet")
    return command


def parse_n_values(text: str) -> list[int]:
    values = [int(item) for item in text.split(",") if item]
    if not values:
        raise ValueError("--n-values must contain at least one value")
    return values


def expected_counts(args: argparse.Namespace) -> dict[str, int]:
    condition_count = len(build_conditions(args))
    method_count = 2 if args.include_fastcs else 1
    return {
        "conditions": condition_count,
        "method_summaries": condition_count * method_count,
    }


def progress_payload(
    args: argparse.Namespace,
    *,
    completed_method_summaries: int,
    running_method: str | None = None,
    elapsed_seconds: float | None = None,
) -> dict[str, object]:
    counts = expected_counts(args)
    total = counts["method_summaries"]
    return {
        "created_or_updated_utc": utc_now(),
        "completed_method_summaries": completed_method_summaries,
        "total_method_summaries": total,
        "completed_conditions_equivalent": completed_method_summaries / (2 if args.include_fastcs else 1),
        "total_conditions": counts["conditions"],
        "running_method": running_method,
        "elapsed_seconds": elapsed_seconds,
        "complete": completed_method_summaries >= total,
    }


def print_progress(payload: dict[str, object], *, final: bool = False) -> None:
    completed = int(payload["completed_method_summaries"])
    total = int(payload["total_method_summaries"])
    fraction = 0.0 if total == 0 else min(1.0, completed / total)
    width = 28
    filled = int(round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    running = payload.get("running_method")
    elapsed = payload.get("elapsed_seconds")
    suffix = ""
    if running:
        suffix += f" | running {running}"
    if elapsed is not None:
        suffix += f" | elapsed {float(elapsed):.1f}s"
    line = f"[{bar}] {completed}/{total} method summaries ({100.0 * fraction:5.1f}%){suffix}"
    print(line if final else "\r" + line, end="\n" if final else "", flush=True)


def jsonable_args(args: argparse.Namespace) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


def summarize_outputs(summary_csv: Path) -> dict[str, object]:
    if not summary_csv.exists():
        return {}
    rows: list[dict[str, str]] = []
    with summary_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    total_method_trial_rows = sum(int(row["trials"]) for row in rows)
    total_mean_work_seconds = sum(float(row["mean_total_time_seconds"]) * int(row["trials"]) for row in rows)
    recover_by_method: dict[str, list[float]] = {}
    for row in rows:
        recover_by_method.setdefault(row["method"], []).append(float(row["mean_recover_time_seconds"]))
    mean_recover_by_method = {
        method: sum(values) / len(values)
        for method, values in recover_by_method.items()
        if values
    }
    return {
        "summary_rows": len(rows),
        "method_trial_rows": total_method_trial_rows,
        "sum_mean_total_time_seconds": total_mean_work_seconds,
        "mean_recover_time_seconds_by_method": mean_recover_by_method,
    }


def concatenate_csv(inputs: list[Path], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    wrote_header = False
    with output.open("w") as out:
        for path in inputs:
            if not path.exists():
                continue
            with path.open() as handle:
                header = handle.readline()
                if not header:
                    continue
                if not wrote_header:
                    out.write(header)
                    wrote_header = True
                for line in handle:
                    out.write(line)
                    rows += 1
    return rows


def build_chunks(conditions: list[ConditionSpec], chunk_size: int) -> list[ChunkSpec]:
    if chunk_size < 1:
        raise ValueError("--condition-chunk-size must be positive")
    chunks: list[ChunkSpec] = []
    for index, offset in enumerate(range(0, len(conditions), chunk_size)):
        limit = min(chunk_size, len(conditions) - offset)
        first = conditions[offset]
        last = conditions[offset + limit - 1]
        chunks.append(
            ChunkSpec(
                chunk_id=f"chunk-{index:05d}-conditions-{offset:05d}-{offset + limit - 1:05d}",
                offset=offset,
                limit=limit,
                first_condition_id=first.condition_id,
                last_condition_id=last.condition_id,
            )
        )
    return chunks


def chunk_paths(paths: dict[str, Path], chunk: ChunkSpec) -> dict[str, Path]:
    chunk_dir = paths["chunks"] / chunk.chunk_id
    return {
        "chunk": chunk_dir,
        "trial_csv": chunk_dir / "trials.csv",
        "summary_csv": chunk_dir / "summary.csv",
        "stdout": chunk_dir / "stdout.log",
        "stderr": chunk_dir / "stderr.log",
        "done": chunk_dir / "done.json",
    }


def chunk_complete(paths: dict[str, Path], chunk: ChunkSpec) -> bool:
    chunk_files = chunk_paths(paths, chunk)
    if not chunk_files["done"].exists() or not chunk_files["trial_csv"].exists() or not chunk_files["summary_csv"].exists():
        return False
    try:
        payload = json.loads(chunk_files["done"].read_text())
    except json.JSONDecodeError:
        return False
    return payload.get("chunk") == asdict(chunk) and payload.get("return_code") == 0


def completed_method_summary_count(paths: dict[str, Path], chunks: list[ChunkSpec], args: argparse.Namespace) -> int:
    completed_conditions = sum(chunk.limit for chunk in chunks if chunk_complete(paths, chunk))
    return completed_conditions * (2 if args.include_fastcs else 1)


def run_one_chunk(
    paths: dict[str, Path],
    chunk: ChunkSpec,
    args: argparse.Namespace,
    *,
    completed_before: int,
    started: float,
) -> tuple[int, int]:
    chunk_files = chunk_paths(paths, chunk)
    chunk_files["chunk"].mkdir(parents=True, exist_ok=True)
    command = build_native_command(args, chunk_files["trial_csv"], chunk_files["summary_csv"], condition_offset=chunk.offset, condition_limit=chunk.limit)
    if chunk_files["done"].exists():
        chunk_files["done"].unlink()
    completed_in_chunk = 0
    last_progress = 0.0
    with chunk_files["stdout"].open("w") as stdout_log, chunk_files["stderr"].open("w") as stderr_log:
        stdout_log.write("$ " + " ".join(command) + "\n\n")
        stdout_log.flush()
        process = subprocess.Popen(
            command,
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
            if args.show_native_output:
                print(line, end="")
            if line.startswith("[condition "):
                completed_in_chunk += 1
                now = time.monotonic()
                payload = progress_payload(
                    args,
                    completed_method_summaries=completed_before + completed_in_chunk,
                    running_method=line.strip().removeprefix("[condition ").removesuffix("]"),
                    elapsed_seconds=now - started,
                )
                write_json(paths["data"] / "progress.json", payload)
                if not args.no_progress and now - last_progress >= args.progress_interval:
                    print_progress(payload)
                    last_progress = now
        return_code = process.wait()
    if return_code == 0:
        write_json(
            chunk_files["done"],
            {
                "completed_utc": utc_now(),
                "chunk": asdict(chunk),
                "return_code": return_code,
                "trial_csv": str(chunk_files["trial_csv"]),
                "summary_csv": str(chunk_files["summary_csv"]),
            },
        )
    return return_code, completed_in_chunk


def finalize_resumable_outputs(paths: dict[str, Path], chunks: list[ChunkSpec]) -> dict[str, int]:
    trial_inputs = [chunk_paths(paths, chunk)["trial_csv"] for chunk in chunks if chunk_complete(paths, chunk)]
    summary_inputs = [chunk_paths(paths, chunk)["summary_csv"] for chunk in chunks if chunk_complete(paths, chunk)]
    return {
        "trial_rows": concatenate_csv(trial_inputs, paths["data"] / "trials.csv"),
        "summary_rows": concatenate_csv(summary_inputs, paths["data"] / "summary.csv"),
    }


def run_resumable_with_progress(paths: dict[str, Path], args: argparse.Namespace) -> int:
    conditions = build_conditions(args)
    chunks = build_chunks(conditions, args.condition_chunk_size)
    method_count = 2 if args.include_fastcs else 1
    start = time.monotonic()
    last_progress = 0.0
    completed = completed_method_summary_count(paths, chunks, args)
    initial_payload = progress_payload(args, completed_method_summaries=completed, elapsed_seconds=0.0)
    write_json(paths["data"] / "progress.json", initial_payload)
    if not args.no_progress:
        print_progress(initial_payload, final=True)

    for chunk in chunks:
        if chunk_complete(paths, chunk):
            continue
        payload = progress_payload(
            args,
            completed_method_summaries=completed,
            running_method=chunk.chunk_id,
            elapsed_seconds=time.monotonic() - start,
        )
        write_json(paths["data"] / "progress.json", payload)
        if not args.no_progress:
            print_progress(payload)
        return_code, completed_in_chunk = run_one_chunk(paths, chunk, args, completed_before=completed, started=start)
        if return_code != 0:
            print(f"chunk failed: {chunk.chunk_id}; see {chunk_paths(paths, chunk)['stderr']}", file=sys.stderr)
            return return_code
        completed += max(completed_in_chunk, method_count * chunk.limit)
        now = time.monotonic()
        payload = progress_payload(
            args,
            completed_method_summaries=completed,
            running_method=chunk.chunk_id,
            elapsed_seconds=now - start,
        )
        write_json(paths["data"] / "progress.json", payload)
        if not args.no_progress and now - last_progress >= args.progress_interval:
            print_progress(payload)
            last_progress = now

    finalize_resumable_outputs(paths, chunks)
    final_payload = progress_payload(
        args,
        completed_method_summaries=completed,
        elapsed_seconds=time.monotonic() - start,
    )
    write_json(paths["data"] / "progress.json", final_payload)
    if not args.no_progress:
        print_progress(final_payload, final=True)
    return 0


def run_native_with_progress(command: list[str], paths: dict[str, Path], args: argparse.Namespace) -> int:
    stdout_path = paths["logs"] / "native.stdout.log"
    stderr_path = paths["logs"] / "native.stderr.log"
    completed_method_summaries = 0
    start = time.monotonic()
    last_progress = 0.0

    initial_payload = progress_payload(args, completed_method_summaries=0, elapsed_seconds=0.0)
    write_json(paths["data"] / "progress.json", initial_payload)
    if not args.no_progress:
        print_progress(initial_payload, final=True)

    with stdout_path.open("w") as stdout_log, stderr_path.open("w") as stderr_log:
        process = subprocess.Popen(
            command,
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
            if args.show_native_output:
                print(line, end="")
            if line.startswith("[condition "):
                completed_method_summaries += 1
                now = time.monotonic()
                payload = progress_payload(
                    args,
                    completed_method_summaries=completed_method_summaries,
                    running_method=line.strip().removeprefix("[condition ").removesuffix("]"),
                    elapsed_seconds=now - start,
                )
                write_json(paths["data"] / "progress.json", payload)
                if not args.no_progress and now - last_progress >= args.progress_interval:
                    print_progress(payload)
                    last_progress = now
        return_code = process.wait()

    final_payload = progress_payload(
        args,
        completed_method_summaries=completed_method_summaries,
        elapsed_seconds=time.monotonic() - start,
    )
    write_json(paths["data"] / "progress.json", final_payload)
    if not args.no_progress:
        print_progress(final_payload, final=True)
    if return_code != 0:
        print(f"native benchmark failed; see {stdout_path} and {stderr_path}", file=sys.stderr)
    return return_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "runtime-scaling", "main-full-support"], default="main-full-support")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-values", default="16384")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--family", default="g2-power-law-profile")
    parser.add_argument("--family-parameter", type=float, default=2.0)
    parser.add_argument("--noise", default="dense-gaussian")
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--tail-repetitions", type=int, default=100)
    parser.add_argument("--count-sketch-depth-multiplier", type=float, default=1.0)
    parser.add_argument("--max-iters", type=int, default=10)
    parser.add_argument("--early-stop-tol", type=float, default=1e-4)
    parser.add_argument("--base-seed", type=int, default=830000)
    parser.add_argument("--baseline-only", action="store_true", help="Do not run the Fischer2025 decoder alongside CoSaMP.")
    parser.add_argument("--include-fastcs", action="store_true", help="Run the Fischer2025 decoder alongside CoSaMP.")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--force-build", action="store_true")
    parser.add_argument("--quiet-native", action="store_true")
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--show-native-output", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Run the native benchmark as one monolithic process instead of resumable condition chunks.")
    parser.add_argument("--condition-chunk-size", type=int, default=1, help="Number of benchmark conditions per resumable native chunk.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mode == "main-full-support" and "--k" not in sys.argv:
        args.k = 0
    args.include_fastcs = (args.include_fastcs or args.mode == "runtime-scaling") and not args.baseline_only
    return args


def main() -> int:
    args = parse_args()
    paths = prepare_output_dir(args.output_dir)
    command = build_native_command(args, paths["data"] / "trials.csv", paths["data"] / "summary.csv")
    conditions = build_conditions(args)
    chunks = build_chunks(conditions, args.condition_chunk_size)
    metadata = {
        "created_or_updated_utc": utc_now(),
        "description": "Gaussian measurements plus CoSaMP baseline benchmark.",
        "runner": str(BENCHMARK_EXE.relative_to(REPO_ROOT)),
        "monolithic_command": command,
        "args": jsonable_args(args),
        "expected_counts": expected_counts(args),
        "resumable": not args.no_resume,
        "condition_count": len(conditions),
        "chunk_count": len(chunks),
        "condition_chunk_size": args.condition_chunk_size,
    }
    write_json(paths["data"] / "run-metadata.json", metadata)
    if args.dry_run:
        if args.no_resume:
            print(" ".join(command))
        else:
            print(f"resumable chunks: {len(chunks)}")
            print(f"conditions: {len(conditions)}")
            if chunks:
                first_paths = chunk_paths(paths, chunks[0])
                first = build_native_command(args, first_paths["trial_csv"], first_paths["summary_csv"], condition_offset=chunks[0].offset, condition_limit=chunks[0].limit)
                print("first chunk:")
                print(" ".join(first))
                if len(chunks) > 1:
                    last_paths = chunk_paths(paths, chunks[-1])
                    last = build_native_command(args, last_paths["trial_csv"], last_paths["summary_csv"], condition_offset=chunks[-1].offset, condition_limit=chunks[-1].limit)
                    print("last chunk:")
                    print(" ".join(last))
        return 0

    ensure_benchmark_built(args.skip_build, args.force_build)
    start = time.monotonic()
    if args.no_resume:
        return_code = run_native_with_progress(command, paths, args)
    else:
        return_code = run_resumable_with_progress(paths, args)
    elapsed = time.monotonic() - start
    if return_code != 0:
        return return_code

    summary = summarize_outputs(paths["data"] / "summary.csv")
    write_json(
        paths["data"] / "run-summary.json",
        {
            "completed_utc": utc_now(),
            "wall_time_seconds": elapsed,
            **summary,
        },
    )
    print(f"[wrapper]")
    print(f"output_dir: {paths['output']}")
    print(f"trial_csv: {paths['data'] / 'trials.csv'}")
    print(f"summary_csv: {paths['data'] / 'summary.csv'}")
    print(f"wrapper_wall_time_seconds: {elapsed:.6f}")
    if summary:
        print(f"summary_rows: {summary['summary_rows']}")
        print(f"method_trial_rows: {summary['method_trial_rows']}")
        print(f"sum_mean_total_time_seconds: {summary['sum_mean_total_time_seconds']:.6f}")
        for method, value in summary["mean_recover_time_seconds_by_method"].items():
            print(f"mean_recover_time_seconds_{method}: {value:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
