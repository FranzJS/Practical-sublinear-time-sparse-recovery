#!/usr/bin/env python3
from __future__ import annotations

"""Run the resumable 36h manuscript-main Fischer2025 C++ benchmark subset.

The Python layer does not run recovery code. It slices the native C++ benchmark
runner into restartable chunks, records chunk completion markers, and prints a
coarse progress bar based on completed benchmark conditions.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_ROOT = REPO_ROOT / "code/cpp"
BENCHMARK_EXE = CPP_ROOT / "build/fastcs_cpp_benchmark"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/fischer2025-36h-main-subset"

CONDITIONS_PER_TIER_POINT = 192
HIDDEN_MAIN_N_VALUES = (4294967296, 1099511627776, 281474976710656)
FULL_MAIN_N_VALUES = (16384, 65536, 262144, 1048576, 4194304)


@dataclass(frozen=True)
class BlockSpec:
    block_id: str
    tier: str
    n_values: tuple[int, ...]
    trials: int
    chunk_size: int

    @property
    def condition_count(self) -> int:
        return CONDITIONS_PER_TIER_POINT * len(self.n_values)


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: str
    block: BlockSpec
    offset: int
    limit: int
    index_in_block: int

    @property
    def condition_count(self) -> int:
        return self.limit

    @property
    def expected_trial_rows(self) -> int:
        return self.limit * self.block.trials


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_blocks(args: argparse.Namespace) -> list[BlockSpec]:
    largest_trials = args.largest_full_trials
    if args.safe_largest_full:
        largest_trials = 40

    blocks = [
        BlockSpec("full-n16384-t100", "full-support", (16384,), 100, 25),
        BlockSpec("full-n65536-t100", "full-support", (65536,), 100, 25),
        BlockSpec("full-n262144-t100", "full-support", (262144,), 100, 25),
        BlockSpec("full-n1048576-t50", "full-support", (1048576,), 50, 10),
        BlockSpec(f"full-n4194304-t{largest_trials}", "full-support", (4194304,), largest_trials, 5),
        BlockSpec("hidden-main-t100", "dimensionally-hidden", HIDDEN_MAIN_N_VALUES, 100, 25),
    ]
    if args.override_trials is not None:
        blocks = [
            BlockSpec(
                block_id=f"{block.block_id}-override-t{args.override_trials}",
                tier=block.tier,
                n_values=block.n_values,
                trials=args.override_trials,
                chunk_size=block.chunk_size,
            )
            for block in blocks
        ]
    if args.chunk_size is not None:
        blocks = [
            BlockSpec(
                block_id=block.block_id,
                tier=block.tier,
                n_values=block.n_values,
                trials=block.trials,
                chunk_size=args.chunk_size,
            )
            for block in blocks
        ]
    return blocks


def build_chunks(blocks: Iterable[BlockSpec]) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    for block in blocks:
        index = 0
        for offset in range(0, block.condition_count, block.chunk_size):
            limit = min(block.chunk_size, block.condition_count - offset)
            chunks.append(
                ChunkSpec(
                    chunk_id=f"{block.block_id}-chunk-{index:04d}",
                    block=block,
                    offset=offset,
                    limit=limit,
                    index_in_block=index,
                )
            )
            index += 1
    return chunks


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


def prepare_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "output": output_dir,
        "data": output_dir / "data",
        "chunks": output_dir / "data/chunks",
        "logs": output_dir / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def chunk_paths(paths: dict[str, Path], chunk: ChunkSpec) -> dict[str, Path]:
    stem = chunk.chunk_id
    return {
        "trials": paths["chunks"] / f"{stem}-trials.csv",
        "summary": paths["chunks"] / f"{stem}-summary.csv",
        "stdout": paths["logs"] / f"{stem}.stdout.log",
        "stderr": paths["logs"] / f"{stem}.stderr.log",
        "done": paths["chunks"] / f"{stem}.done.json",
    }


def count_csv_data_rows(path: Path) -> int:
    if not path.exists():
        return -1
    with path.open("rb") as handle:
        line_count = sum(1 for _ in handle)
    return max(0, line_count - 1)


def completed_chunk(paths: dict[str, Path], chunk: ChunkSpec) -> bool:
    cp = chunk_paths(paths, chunk)
    if not cp["done"].exists() or not cp["trials"].exists() or not cp["summary"].exists():
        return False
    try:
        marker = json.loads(cp["done"].read_text())
    except json.JSONDecodeError:
        return False
    expected = {
        "chunk_id": chunk.chunk_id,
        "trials": chunk.block.trials,
        "condition_count": chunk.condition_count,
        "expected_trial_rows": chunk.expected_trial_rows,
    }
    for key, value in expected.items():
        if marker.get(key) != value:
            return False
    return (
        count_csv_data_rows(cp["summary"]) == chunk.condition_count
        and count_csv_data_rows(cp["trials"]) == chunk.expected_trial_rows
    )


def write_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_plan(paths: dict[str, Path], blocks: list[BlockSpec], chunks: list[ChunkSpec], args: argparse.Namespace) -> None:
    plan = {
        "created_or_updated_utc": utc_now(),
        "description": "Resumable 36h manuscript-main Fischer2025 benchmark subset.",
        "runner": str(BENCHMARK_EXE.relative_to(REPO_ROOT)),
        "jobs": args.jobs,
        "blocks": [asdict(block) | {"condition_count": block.condition_count} for block in blocks],
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "block_id": chunk.block.block_id,
                "tier": chunk.block.tier,
                "n_values": list(chunk.block.n_values),
                "trials": chunk.block.trials,
                "offset": chunk.offset,
                "limit": chunk.limit,
                "expected_trial_rows": chunk.expected_trial_rows,
            }
            for chunk in chunks
        ],
    }
    write_json(paths["data"] / "benchmark-plan.json", plan)

    with (paths["data"] / "chunks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "chunk_id",
                "block_id",
                "tier",
                "n_values",
                "trials",
                "offset",
                "limit",
                "expected_trial_rows",
            ],
        )
        writer.writeheader()
        for chunk in chunks:
            writer.writerow(
                {
                    "chunk_id": chunk.chunk_id,
                    "block_id": chunk.block.block_id,
                    "tier": chunk.block.tier,
                    "n_values": ",".join(str(value) for value in chunk.block.n_values),
                    "trials": chunk.block.trials,
                    "offset": chunk.offset,
                    "limit": chunk.limit,
                    "expected_trial_rows": chunk.expected_trial_rows,
                }
            )


def progress_payload(paths: dict[str, Path], chunks: list[ChunkSpec], running_chunk: str | None = None) -> dict[str, object]:
    completed = [chunk for chunk in chunks if completed_chunk(paths, chunk)]
    completed_conditions = sum(chunk.condition_count for chunk in completed)
    total_conditions = sum(chunk.condition_count for chunk in chunks)
    completed_trials = sum(chunk.expected_trial_rows for chunk in completed)
    total_trials = sum(chunk.expected_trial_rows for chunk in chunks)
    return {
        "updated_utc": utc_now(),
        "completed_chunks": len(completed),
        "total_chunks": len(chunks),
        "completed_conditions": completed_conditions,
        "total_conditions": total_conditions,
        "completed_trial_rows": completed_trials,
        "total_trial_rows": total_trials,
        "running_chunk": running_chunk,
        "complete": len(completed) == len(chunks),
    }


def print_progress(payload: dict[str, object], *, running_seconds: float | None = None, final: bool = False) -> None:
    completed = int(payload["completed_conditions"])
    total = int(payload["total_conditions"])
    fraction = 0.0 if total == 0 else completed / total
    width = 30
    filled = int(round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    running_chunk = payload.get("running_chunk")
    suffix = ""
    if running_chunk:
        suffix = f" | running {running_chunk}"
        if running_seconds is not None:
            suffix += f" {running_seconds / 60.0:.1f}m"
    line = (
        f"[{bar}] {completed}/{total} conditions "
        f"({100.0 * fraction:5.1f}%) | chunks {payload['completed_chunks']}/{payload['total_chunks']}{suffix}"
    )
    if sys.stdout.isatty():
        if final:
            print("\r" + line, flush=True)
        else:
            print("\r" + line, end="", flush=True)
    else:
        print(line, flush=True)


def command_for_chunk(chunk: ChunkSpec, csv_path: Path, summary_path: Path, jobs: int) -> list[str]:
    command = [
        str(BENCHMARK_EXE),
        "--mode",
        "manuscript-main",
        "--tiers",
        chunk.block.tier,
        "--trials",
        str(chunk.block.trials),
        "--jobs",
        str(jobs),
        "--condition-offset",
        str(chunk.offset),
        "--condition-limit",
        str(chunk.limit),
        "--csv",
        str(csv_path),
        "--summary-csv",
        str(summary_path),
        "--quiet",
    ]
    if chunk.block.tier == "full-support":
        command.extend(["--full-n-values", ",".join(str(value) for value in chunk.block.n_values)])
    elif chunk.block.tier == "dimensionally-hidden":
        command.extend(["--hidden-n-values", ",".join(str(value) for value in chunk.block.n_values)])
    else:
        raise ValueError(f"unsupported tier {chunk.block.tier!r}")
    return command


def run_chunk(paths: dict[str, Path], chunk: ChunkSpec, jobs: int, progress_interval: float, all_chunks: list[ChunkSpec]) -> None:
    cp = chunk_paths(paths, chunk)
    tmp_trials = cp["trials"].with_suffix(".csv.tmp")
    tmp_summary = cp["summary"].with_suffix(".csv.tmp")
    for path in (tmp_trials, tmp_summary):
        if path.exists():
            path.unlink()

    command = command_for_chunk(chunk, tmp_trials, tmp_summary, jobs)
    with cp["stdout"].open("w") as stdout, cp["stderr"].open("w") as stderr:
        stdout.write("$ " + " ".join(command) + "\n\n")
        stdout.flush()
        started = time.monotonic()
        process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=stdout, stderr=stderr)
        try:
            while True:
                return_code = process.poll()
                elapsed = time.monotonic() - started
                payload = progress_payload(paths, all_chunks, running_chunk=chunk.chunk_id)
                print_progress(payload, running_seconds=elapsed)
                write_json(paths["data"] / "progress.json", payload)
                if return_code is not None:
                    break
                time.sleep(progress_interval)
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise

    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)

    if count_csv_data_rows(tmp_summary) != chunk.condition_count:
        raise RuntimeError(f"{chunk.chunk_id} wrote an unexpected number of summary rows")
    if count_csv_data_rows(tmp_trials) != chunk.expected_trial_rows:
        raise RuntimeError(f"{chunk.chunk_id} wrote an unexpected number of trial rows")

    tmp_trials.replace(cp["trials"])
    tmp_summary.replace(cp["summary"])
    marker = {
        "chunk_id": chunk.chunk_id,
        "block_id": chunk.block.block_id,
        "completed_utc": utc_now(),
        "tier": chunk.block.tier,
        "n_values": list(chunk.block.n_values),
        "trials": chunk.block.trials,
        "condition_offset": chunk.offset,
        "condition_count": chunk.condition_count,
        "expected_trial_rows": chunk.expected_trial_rows,
        "stdout_log": str(cp["stdout"].relative_to(paths["output"])),
        "stderr_log": str(cp["stderr"].relative_to(paths["output"])),
    }
    write_json(cp["done"], marker)


def concatenate_csv(inputs: list[Path], output: Path) -> None:
    tmp = output.with_suffix(output.suffix + ".tmp")
    wrote_header = False
    with tmp.open("w", newline="") as out:
        for path in inputs:
            with path.open(newline="") as handle:
                header = handle.readline()
                if not header:
                    continue
                if not wrote_header:
                    out.write(header)
                    wrote_header = True
                shutil.copyfileobj(handle, out)
    tmp.replace(output)


def aggregate_completed_chunks(paths: dict[str, Path], chunks: list[ChunkSpec]) -> None:
    completed = [chunk for chunk in chunks if completed_chunk(paths, chunk)]
    if not completed:
        return
    trial_files = [chunk_paths(paths, chunk)["trials"] for chunk in completed]
    summary_files = [chunk_paths(paths, chunk)["summary"] for chunk in completed]
    concatenate_csv(trial_files, paths["data"] / "trials.csv")
    concatenate_csv(summary_files, paths["data"] / "condition-summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--largest-full-trials", type=int, default=50)
    parser.add_argument("--safe-largest-full", action="store_true", help="Use 40 trials for n=4194304 instead of the default 50.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override every block's condition chunk size.")
    parser.add_argument("--override-trials", type=int, default=None, help="Use this trial count for every block; intended for smoke tests.")
    parser.add_argument("--stop-after-chunks", type=int, default=None, help="Stop after this many newly executed chunks.")
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true", help="Write the plan and print current progress without running chunks.")
    parser.add_argument("--force-build", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.chunk_size is not None and args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    if args.override_trials is not None and args.override_trials < 1:
        raise ValueError("--override-trials must be positive")
    if args.largest_full_trials < 1:
        raise ValueError("--largest-full-trials must be positive")

    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    paths = prepare_dirs(output_dir)
    ensure_benchmark_built(skip_build=args.skip_build, force_build=args.force_build)

    blocks = build_blocks(args)
    chunks = build_chunks(blocks)
    write_plan(paths, blocks, chunks, args)

    payload = progress_payload(paths, chunks)
    write_json(paths["data"] / "progress.json", payload)
    print_progress(payload, final=True)

    if args.dry_run:
        print(f"Plan written to {paths['data'] / 'benchmark-plan.json'}")
        return 0

    newly_executed = 0
    try:
        for chunk in chunks:
            if completed_chunk(paths, chunk):
                continue
            if args.stop_after_chunks is not None and newly_executed >= args.stop_after_chunks:
                break
            run_chunk(paths, chunk, args.jobs, args.progress_interval, chunks)
            newly_executed += 1
            payload = progress_payload(paths, chunks)
            write_json(paths["data"] / "progress.json", payload)
            print_progress(payload, final=True)
    except KeyboardInterrupt:
        print("\nInterrupted; completed chunks remain resumable.", file=sys.stderr)
        aggregate_completed_chunks(paths, chunks)
        write_json(paths["data"] / "progress.json", progress_payload(paths, chunks))
        return 130
    except Exception as error:
        print(f"\nBenchmark stopped: {error}", file=sys.stderr)
        aggregate_completed_chunks(paths, chunks)
        write_json(paths["data"] / "progress.json", progress_payload(paths, chunks))
        return 1

    aggregate_completed_chunks(paths, chunks)
    payload = progress_payload(paths, chunks)
    write_json(paths["data"] / "progress.json", payload)
    print_progress(payload, final=True)
    if payload["complete"]:
        print(f"Complete. Aggregated CSVs are in {paths['data']}")
    else:
        print(f"Stopped after {newly_executed} newly executed chunks. Re-run the same command to resume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
