#!/usr/bin/env python3
from __future__ import annotations

"""Run the resumable full manuscript Fischer2025 C++ benchmark.

This launcher is intentionally separate from the 36h subset runner. It includes
the full main Cartesian manuscript grid, the c1 appendix grid, and the reduced
representative diagnostic sweeps described in `main.tex`.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from run_fischer2025_36h_main_subset import (
    BENCHMARK_EXE,
    CONDITIONS_PER_TIER_POINT,
    REPO_ROOT,
    concatenate_csv,
    count_csv_data_rows,
    ensure_benchmark_built,
    prepare_dirs,
    print_progress,
    utc_now,
    write_json,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/fischer2025-full-manuscript-benchmark"

DENSE_GAUSSIAN_NOISE = "dense-gaussian"
DENSE_STUDENT_T_NOISE = "dense-student-t"
SPARSE_PARETO_IMPULSES_NOISE = "sparse-pareto-impulses"
POWER_LAW_TAIL_FAMILY = "c1-power-law-tail"
MULTISCALE_DYADIC_TAIL_FAMILY = "c3-multiscale-dyadic-tail"
HEAVY_TAIL_SHOULDER_FAMILY = "h1-heavy-tail-shoulder-guard-dust"
EXPONENTIAL_PROFILE_FAMILY = "g1-exponential-profile"
POWER_LAW_PROFILE_FAMILY = "g2-power-law-profile"
CROWDED_SHOULDER_PROFILE_FAMILY = "g3-crowded-shoulder-profile"
APPENDIX_C1_CONDITIONS_PER_TIER_POINT = 48

MAIN_FULL_N_VALUES = (16384, 65536, 262144, 1048576, 4194304)
MAIN_HIDDEN_N_VALUES = (4294967296, 1099511627776, 281474976710656)

FULL_FIXED_K_N_VALUES = (65536, 262144, 1048576, 4194304)
FULL_FIXED_N_K_VALUES = (64, 256, 1024, 4096)
HIDDEN_FIXED_K_N_VALUES = (16777216, 4294967296, 1099511627776, 281474976710656, 72057594037927936)
HIDDEN_FIXED_N_K_VALUES = (64, 256, 1024, 4096, 16384, 65536)
HIDDEN_FIXED_N = 1099511627776
HIDDEN_ULTRA_K = 100000


@dataclass(frozen=True)
class RepresentativeConfig:
    label: str
    family: str
    family_parameter: float
    noise: str
    rho: float


@dataclass(frozen=True)
class BlockSpec:
    block_id: str
    benchmark_group: str
    mode: str
    tier: str
    n_values: tuple[int, ...]
    k: int | None
    family: str | None
    family_parameter: float | None
    noise: str | None
    rho: float | None
    trials: int
    chunk_size: int

    @property
    def condition_count(self) -> int:
        if self.mode == "manuscript-main":
            return CONDITIONS_PER_TIER_POINT * len(self.n_values)
        if self.mode == "appendix-c1":
            return APPENDIX_C1_CONDITIONS_PER_TIER_POINT * len(self.n_values)
        if self.mode == "single":
            return 1
        raise ValueError(f"unsupported mode {self.mode!r}")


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


FULL_DIAGNOSTIC_REPRESENTATIVES = (
    RepresentativeConfig("low-c1-gaussian-rho0p1", POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1),
    RepresentativeConfig("medium-c3-pareto-rho0p3", MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3),
    RepresentativeConfig("high-h1-student-rho0p3", HEAVY_TAIL_SHOULDER_FAMILY, 0.45, DENSE_STUDENT_T_NOISE, 0.3),
)

HIDDEN_DIAGNOSTIC_REPRESENTATIVES = (
    RepresentativeConfig("low-c1-gaussian-rho0p1", POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1),
    RepresentativeConfig("medium-c3-pareto-rho0p3", MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3),
    RepresentativeConfig("high-g2-student-rho0p3", POWER_LAW_PROFILE_FAMILY, 3.0, DENSE_STUDENT_T_NOISE, 0.3),
)


def main_blocks(args: argparse.Namespace) -> list[BlockSpec]:
    trials = args.override_trials if args.override_trials is not None else args.main_trials
    chunk_override = args.chunk_size
    return [
        BlockSpec("main-full-n16384", "main-full-support", "manuscript-main", "full-support", (16384,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("main-full-n65536", "main-full-support", "manuscript-main", "full-support", (65536,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("main-full-n262144", "main-full-support", "manuscript-main", "full-support", (262144,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("main-full-n1048576", "main-full-support", "manuscript-main", "full-support", (1048576,), None, None, None, None, None, trials, chunk_override or 10),
        BlockSpec("main-full-n4194304", "main-full-support", "manuscript-main", "full-support", (4194304,), None, None, None, None, None, trials, chunk_override or 5),
        BlockSpec("main-hidden", "main-dimensionally-hidden", "manuscript-main", "dimensionally-hidden", MAIN_HIDDEN_N_VALUES, None, None, None, None, None, trials, chunk_override or 25),
    ]


def appendix_blocks(args: argparse.Namespace) -> list[BlockSpec]:
    trials = args.override_trials if args.override_trials is not None else args.main_trials
    chunk_override = args.chunk_size
    return [
        BlockSpec("appendix-c1-full-n16384", "appendix-c1-full-support", "appendix-c1", "full-support", (16384,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("appendix-c1-full-n65536", "appendix-c1-full-support", "appendix-c1", "full-support", (65536,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("appendix-c1-full-n262144", "appendix-c1-full-support", "appendix-c1", "full-support", (262144,), None, None, None, None, None, trials, chunk_override or 25),
        BlockSpec("appendix-c1-full-n1048576", "appendix-c1-full-support", "appendix-c1", "full-support", (1048576,), None, None, None, None, None, trials, chunk_override or 10),
        BlockSpec("appendix-c1-full-n4194304", "appendix-c1-full-support", "appendix-c1", "full-support", (4194304,), None, None, None, None, None, trials, chunk_override or 5),
        BlockSpec("appendix-c1-hidden", "appendix-c1-dimensionally-hidden", "appendix-c1", "dimensionally-hidden", MAIN_HIDDEN_N_VALUES, None, None, None, None, None, trials, chunk_override or 25),
    ]


def diagnostic_block(benchmark_group: str, tier: str, n: int, k: int, representative: RepresentativeConfig, trials: int) -> BlockSpec:
    block_id = (
        f"diagnostic-{benchmark_group}"
        f"-n{n}-k{k}-{representative.label}"
    )
    return BlockSpec(
        block_id=block_id,
        benchmark_group=f"diagnostic-{benchmark_group}",
        mode="single",
        tier=tier,
        n_values=(n,),
        k=k,
        family=representative.family,
        family_parameter=representative.family_parameter,
        noise=representative.noise,
        rho=representative.rho,
        trials=trials,
        chunk_size=1,
    )


def diagnostic_blocks(args: argparse.Namespace) -> list[BlockSpec]:
    trials = args.override_trials if args.override_trials is not None else args.diagnostic_trials
    blocks: list[BlockSpec] = []

    for n in FULL_FIXED_K_N_VALUES:
        for representative in FULL_DIAGNOSTIC_REPRESENTATIVES:
            blocks.append(diagnostic_block("full-fixed-k256", "full-support", n, 256, representative, trials))
    for k in FULL_FIXED_N_K_VALUES:
        for representative in FULL_DIAGNOSTIC_REPRESENTATIVES:
            blocks.append(diagnostic_block("full-fixed-n1048576", "full-support", 1048576, k, representative, trials))

    for n in HIDDEN_FIXED_K_N_VALUES:
        for representative in HIDDEN_DIAGNOSTIC_REPRESENTATIVES:
            blocks.append(diagnostic_block("hidden-fixed-k1024", "dimensionally-hidden", n, 1024, representative, trials))
    for k in HIDDEN_FIXED_N_K_VALUES:
        for representative in HIDDEN_DIAGNOSTIC_REPRESENTATIVES:
            blocks.append(diagnostic_block("hidden-fixed-n1099511627776", "dimensionally-hidden", HIDDEN_FIXED_N, k, representative, trials))
    for representative in HIDDEN_DIAGNOSTIC_REPRESENTATIVES:
        blocks.append(diagnostic_block("hidden-ultra-k100000", "dimensionally-hidden", HIDDEN_FIXED_N, HIDDEN_ULTRA_K, representative, trials))

    return blocks


def build_blocks(args: argparse.Namespace) -> list[BlockSpec]:
    sections = set(args.sections.split(","))
    allowed = {"all", "main", "appendix", "diagnostics"}
    if not sections <= allowed:
        raise ValueError("--sections must be one of all, main, appendix, diagnostics, or a comma-separated subset of main,appendix,diagnostics")
    if "all" in sections:
        sections = {"main", "appendix", "diagnostics"}

    blocks: list[BlockSpec] = []
    if "main" in sections:
        blocks.extend(main_blocks(args))
    if "appendix" in sections:
        blocks.extend(appendix_blocks(args))
    if "diagnostics" in sections:
        blocks.extend(diagnostic_blocks(args))
    return blocks


def build_chunks(blocks: list[BlockSpec]) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    for block in blocks:
        for index, offset in enumerate(range(0, block.condition_count, block.chunk_size)):
            limit = min(block.chunk_size, block.condition_count - offset)
            chunks.append(ChunkSpec(f"{block.block_id}-chunk-{index:04d}", block, offset, limit, index))
    return chunks


def chunk_paths(paths: dict[str, Path], chunk: ChunkSpec) -> dict[str, Path]:
    stem = chunk.chunk_id
    return {
        "trials": paths["chunks"] / f"{stem}-trials.csv",
        "summary": paths["chunks"] / f"{stem}-summary.csv",
        "stdout": paths["logs"] / f"{stem}.stdout.log",
        "stderr": paths["logs"] / f"{stem}.stderr.log",
        "done": paths["chunks"] / f"{stem}.done.json",
    }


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
        "benchmark_group": chunk.block.benchmark_group,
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


def progress_payload(paths: dict[str, Path], chunks: list[ChunkSpec], running_chunk: str | None = None) -> dict[str, object]:
    completed = [chunk for chunk in chunks if completed_chunk(paths, chunk)]
    completed_conditions = sum(chunk.condition_count for chunk in completed)
    total_conditions = sum(chunk.condition_count for chunk in chunks)
    completed_trials = sum(chunk.expected_trial_rows for chunk in completed)
    total_trials = sum(chunk.expected_trial_rows for chunk in chunks)
    return {
        "updated_utc": utc_now(),
        "benchmark_label": "fischer2025-full-manuscript-benchmark",
        "completed_chunks": len(completed),
        "total_chunks": len(chunks),
        "completed_conditions": completed_conditions,
        "total_conditions": total_conditions,
        "completed_trial_rows": completed_trials,
        "total_trial_rows": total_trials,
        "running_chunk": running_chunk,
        "complete": len(completed) == len(chunks),
    }


def write_plan(paths: dict[str, Path], blocks: list[BlockSpec], chunks: list[ChunkSpec], args: argparse.Namespace) -> None:
    plan = {
        "created_or_updated_utc": utc_now(),
        "benchmark_label": "fischer2025-full-manuscript-benchmark",
        "description": "Full manuscript benchmark: main Cartesian grid, c1 appendix grid, and reduced representative diagnostics from main.tex.",
        "runner": str(BENCHMARK_EXE.relative_to(REPO_ROOT)),
        "jobs": args.jobs,
        "main_trials": args.override_trials if args.override_trials is not None else args.main_trials,
        "diagnostic_trials": args.override_trials if args.override_trials is not None else args.diagnostic_trials,
        "diagnostic_policy": "Three representative low/medium/high configurations per diagnostic point, matching the model used in query-log/query_099_999_988.md.",
        "blocks": [asdict(block) | {"condition_count": block.condition_count} for block in blocks],
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "block_id": chunk.block.block_id,
                "benchmark_group": chunk.block.benchmark_group,
                "mode": chunk.block.mode,
                "tier": chunk.block.tier,
                "n_values": list(chunk.block.n_values),
                "k": chunk.block.k,
                "family": chunk.block.family,
                "family_parameter": chunk.block.family_parameter,
                "noise": chunk.block.noise,
                "rho": chunk.block.rho,
                "trials": chunk.block.trials,
                "offset": chunk.offset,
                "limit": chunk.limit,
                "expected_trial_rows": chunk.expected_trial_rows,
            }
            for chunk in chunks
        ],
    }
    write_json(paths["data"] / "benchmark-plan.json", plan)
    write_json(
        paths["data"] / "benchmark-label.json",
        {
            "benchmark_label": "fischer2025-full-manuscript-benchmark",
            "output_dir": str(paths["output"]),
            "related_benchmark": "fischer2025-36h-main-subset uses a separate output directory and trial policy.",
            "updated_utc": utc_now(),
        },
    )

    with (paths["data"] / "chunks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "chunk_id",
                "block_id",
                "benchmark_group",
                "mode",
                "tier",
                "n_values",
                "k",
                "family",
                "family_parameter",
                "noise",
                "rho",
                "trials",
                "offset",
                "limit",
                "expected_trial_rows",
            ],
        )
        writer.writeheader()
        for chunk in chunks:
            block = chunk.block
            writer.writerow(
                {
                    "chunk_id": chunk.chunk_id,
                    "block_id": block.block_id,
                    "benchmark_group": block.benchmark_group,
                    "mode": block.mode,
                    "tier": block.tier,
                    "n_values": ",".join(str(value) for value in block.n_values),
                    "k": "" if block.k is None else block.k,
                    "family": "" if block.family is None else block.family,
                    "family_parameter": "" if block.family_parameter is None else block.family_parameter,
                    "noise": "" if block.noise is None else block.noise,
                    "rho": "" if block.rho is None else block.rho,
                    "trials": block.trials,
                    "offset": chunk.offset,
                    "limit": chunk.limit,
                    "expected_trial_rows": chunk.expected_trial_rows,
                }
            )


def command_for_chunk(chunk: ChunkSpec, csv_path: Path, summary_path: Path, jobs: int) -> list[str]:
    block = chunk.block
    command = [
        str(BENCHMARK_EXE),
        "--mode",
        block.mode,
        "--trials",
        str(block.trials),
        "--jobs",
        str(jobs),
        "--csv",
        str(csv_path),
        "--summary-csv",
        str(summary_path),
        "--quiet",
    ]
    if block.mode in {"manuscript-main", "appendix-c1"}:
        command.extend(
            [
                "--tiers",
                block.tier,
                "--condition-offset",
                str(chunk.offset),
                "--condition-limit",
                str(chunk.limit),
            ]
        )
        if block.tier == "full-support":
            command.extend(["--full-n-values", ",".join(str(value) for value in block.n_values)])
        elif block.tier == "dimensionally-hidden":
            command.extend(["--hidden-n-values", ",".join(str(value) for value in block.n_values)])
        else:
            raise ValueError(f"unsupported tier {block.tier!r}")
        return command

    if block.mode == "single":
        if block.k is None or block.family is None or block.family_parameter is None or block.noise is None or block.rho is None:
            raise ValueError(f"incomplete single-condition block {block.block_id}")
        command.extend(
            [
                "--condition-id",
                block.block_id,
                "--tier",
                block.tier,
                "--n",
                str(block.n_values[0]),
                "--k",
                str(block.k),
                "--family",
                block.family,
                "--family-parameter",
                str(block.family_parameter),
                "--noise",
                block.noise,
                "--rho",
                str(block.rho),
            ]
        )
        return command

    raise ValueError(f"unsupported mode {block.mode!r}")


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
        "benchmark_group": chunk.block.benchmark_group,
        "benchmark_label": "fischer2025-full-manuscript-benchmark",
        "completed_utc": utc_now(),
        "mode": chunk.block.mode,
        "tier": chunk.block.tier,
        "n_values": list(chunk.block.n_values),
        "k": chunk.block.k,
        "family": chunk.block.family,
        "family_parameter": chunk.block.family_parameter,
        "noise": chunk.block.noise,
        "rho": chunk.block.rho,
        "trials": chunk.block.trials,
        "condition_offset": chunk.offset,
        "condition_count": chunk.condition_count,
        "expected_trial_rows": chunk.expected_trial_rows,
        "stdout_log": str(cp["stdout"].relative_to(paths["output"])),
        "stderr_log": str(cp["stderr"].relative_to(paths["output"])),
    }
    write_json(cp["done"], marker)


def aggregate_full_chunks(paths: dict[str, Path], chunks: list[ChunkSpec]) -> None:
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
    parser.add_argument("--main-trials", type=int, default=100)
    parser.add_argument("--diagnostic-trials", type=int, default=100)
    parser.add_argument("--override-trials", type=int, default=None, help="Use this trial count for every block; intended for smoke tests.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override main-grid chunk sizes. Diagnostic chunks remain one condition each.")
    parser.add_argument("--sections", default="all", help="all, main, diagnostics, or main,diagnostics")
    parser.add_argument("--stop-after-chunks", type=int, default=None)
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-build", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.main_trials < 1 or args.diagnostic_trials < 1:
        raise ValueError("trial counts must be positive")
    if args.override_trials is not None and args.override_trials < 1:
        raise ValueError("--override-trials must be positive")
    if args.chunk_size is not None and args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")

    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    paths = prepare_dirs(output_dir)
    ensure_benchmark_built(skip_build=args.skip_build, force_build=args.force_build)

    blocks = build_blocks(args)
    chunks = build_chunks(blocks)
    if not chunks:
        raise ValueError("no benchmark chunks selected")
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
        aggregate_full_chunks(paths, chunks)
        write_json(paths["data"] / "progress.json", progress_payload(paths, chunks))
        return 130
    except Exception as error:
        print(f"\nBenchmark stopped: {error}", file=sys.stderr)
        aggregate_full_chunks(paths, chunks)
        write_json(paths["data"] / "progress.json", progress_payload(paths, chunks))
        return 1

    aggregate_full_chunks(paths, chunks)
    payload = progress_payload(paths, chunks)
    write_json(paths["data"] / "progress.json", payload)
    print_progress(payload, final=True)
    if payload["complete"]:
        print(f"Complete. Aggregated full-benchmark CSVs are in {paths['data']}")
    else:
        print(f"Stopped after {newly_executed} newly executed chunks. Re-run the same command to resume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
