#!/usr/bin/env python3
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Callable

import numpy as np

from fastcs.compact_fast import COMPACT_FAST_EXECUTION_TIER, REFERENCE_EXECUTION_TIER, validate_compact_fast_params
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.manuscript_signals import (
    CROWDED_SHOULDER_PROFILE_FAMILY,
    DEFAULT_ACTIVE_SET_MULTIPLIER,
    DENSE_GAUSSIAN_NOISE,
    DENSE_STUDENT_T_NOISE,
    EXPONENTIAL_PROFILE_FAMILY,
    MULTISCALE_DYADIC_TAIL_FAMILY,
    NEAR_THRESHOLD_DECOY_FAMILY,
    POWER_LAW_PROFILE_FAMILY,
    POWER_LAW_TAIL_FAMILY,
    SPARSE_PARETO_IMPULSES_NOISE,
    SignalLike,
    generate_dimensionally_hidden_signal,
    generate_full_support_signal,
    analytical_rms_calibration_scale,
    scale_signal,
)
from fastcs.study import measurement_breakdown, measurement_count, run_parameter_grid

SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], SignalLike]


def format_value(value: object) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if np.isnan(value):
            return 'nan'
        if np.isinf(value):
            return 'inf' if value > 0 else '-inf'
        return f'{value:.6f}'
    return str(value)


def print_section(title: str, values: dict[str, object]) -> None:
    print(f'[{title}]')
    for key, value in values.items():
        print(f'{key}: {format_value(value)}')
    print()


def mean_value(rows: list[dict[str, object]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def quantile(rows: list[dict[str, object]], key: str, q: float) -> float:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return float(np.quantile(values, q))


def c_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / (params.k * np.log2(max(params.n, 2))))


def scheduled_count_sketch_depth(multiplier: float, n: int) -> int:
    if multiplier <= 0.0:
        raise ValueError('count_sketch_depth_multiplier must be positive')
    return max(1, int(np.ceil(multiplier * np.log2(max(n, 2)))))


def condition_label(condition: 'BenchmarkCondition') -> str:
    return f"{condition.condition_id}::{condition.signal_family}::{condition.noise_model}"


@dataclass(frozen=True)
class ExecutionConfig:
    signal_seeds: tuple[int, ...]
    base_plan_seed: int


@dataclass(frozen=True)
class ProblemConfig:
    full_n: int
    hidden_n: int
    k: int
    epsilon: float


@dataclass(frozen=True)
class AlgorithmConfig:
    d_hash: int
    coding_scheme: str
    alpha_bucket: float
    alpha_signature: float
    structured_redundancy_factor: float
    structured_min_symbol_errors: int
    structured_min_inner_distance: int
    alpha_count_sketch: float
    count_sketch_depth_multiplier: float
    theta_accept: float
    beta_output: float
    alpha_sample: float
    c0: int
    tail_estimation_model: str
    tail_repetitions: int
    decode_max_distance_fraction: float
    compute_code_distance_diagnostics: bool


@dataclass(frozen=True)
class BenchmarkCondition:
    condition_id: str
    tier: str
    signal_family: str
    family_parameter: float
    noise_model: str
    perturbation_strength: float
    calibration_seed: int


@dataclass(frozen=True)
class BenchmarkPreset:
    execution: ExecutionConfig
    problem: ProblemConfig
    algorithm: AlgorithmConfig
    conditions: tuple[BenchmarkCondition, ...]


DEFAULT_BENCHMARK = BenchmarkPreset(
    execution=ExecutionConfig(
        signal_seeds=(11, 12),
        base_plan_seed=880_000,
    ),
    problem=ProblemConfig(
        full_n=2**14,
        hidden_n=2**24,
        k=32,
        epsilon=1.0,
    ),
    algorithm=AlgorithmConfig(
        d_hash=3,
        coding_scheme='structured-balanced',
        alpha_bucket=3.0,
        alpha_signature=1.0,
        structured_redundancy_factor=1.2,
        structured_min_symbol_errors=1,
        structured_min_inner_distance=2,
        alpha_count_sketch=3.0,
        count_sketch_depth_multiplier=1.0,
        theta_accept=1.5,
        beta_output=3.0,
        alpha_sample=8.0,
        c0=128,
        tail_estimation_model='default',
        tail_repetitions=100,
        decode_max_distance_fraction=0.15,
        compute_code_distance_diagnostics=False,
    ),
    conditions=(
        BenchmarkCondition('full-c1-gaussian', 'full-support', POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1, 101),
        BenchmarkCondition('full-c2-student', 'full-support', NEAR_THRESHOLD_DECOY_FAMILY, 0.4, DENSE_STUDENT_T_NOISE, 0.1, 102),
        BenchmarkCondition('full-c3-pareto', 'full-support', MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 103),
        BenchmarkCondition('full-g1-gaussian', 'full-support', EXPONENTIAL_PROFILE_FAMILY, 1.0, DENSE_GAUSSIAN_NOISE, 0.1, 104),
        BenchmarkCondition('full-g2-student', 'full-support', POWER_LAW_PROFILE_FAMILY, 1.5, DENSE_STUDENT_T_NOISE, 0.1, 105),
        BenchmarkCondition('full-g3-pareto', 'full-support', CROWDED_SHOULDER_PROFILE_FAMILY, 3.0, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 106),
        BenchmarkCondition('hidden-c1-gaussian', 'dimensionally-hidden', POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1, 201),
        BenchmarkCondition('hidden-c2-student', 'dimensionally-hidden', NEAR_THRESHOLD_DECOY_FAMILY, 0.4, DENSE_STUDENT_T_NOISE, 0.1, 202),
        BenchmarkCondition('hidden-c3-pareto', 'dimensionally-hidden', MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 203),
        BenchmarkCondition('hidden-g1-gaussian', 'dimensionally-hidden', EXPONENTIAL_PROFILE_FAMILY, 1.0, DENSE_GAUSSIAN_NOISE, 0.1, 204),
        BenchmarkCondition('hidden-g2-student', 'dimensionally-hidden', POWER_LAW_PROFILE_FAMILY, 1.5, DENSE_STUDENT_T_NOISE, 0.1, 205),
        BenchmarkCondition('hidden-g3-pareto', 'dimensionally-hidden', CROWDED_SHOULDER_PROFILE_FAMILY, 3.0, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 206),
    ),
)


def build_params(problem_n: int, preset: BenchmarkPreset) -> Fischer2025Parameters:
    algorithm = preset.algorithm
    actual_count_sketch_depth = scheduled_count_sketch_depth(algorithm.count_sketch_depth_multiplier, problem_n)
    params = Fischer2025Parameters(
        n=problem_n,
        k=preset.problem.k,
        epsilon=preset.problem.epsilon,
        d_hash=algorithm.d_hash,
        coding_scheme=algorithm.coding_scheme,
        alpha_bucket=algorithm.alpha_bucket,
        alpha_signature=algorithm.alpha_signature,
        structured_redundancy_factor=algorithm.structured_redundancy_factor,
        structured_min_symbol_errors=algorithm.structured_min_symbol_errors,
        structured_min_inner_distance=algorithm.structured_min_inner_distance,
        alpha_count_sketch=algorithm.alpha_count_sketch,
        count_sketch_depth=actual_count_sketch_depth,
        theta_accept=algorithm.theta_accept,
        beta_output=algorithm.beta_output,
        alpha_sample=algorithm.alpha_sample,
        c0=algorithm.c0,
        tail_estimation_model=algorithm.tail_estimation_model,
        tail_repetitions=algorithm.tail_repetitions,
        decode_max_distance_fraction=algorithm.decode_max_distance_fraction,
        compute_code_distance_diagnostics=algorithm.compute_code_distance_diagnostics,
    )
    if problem_n == preset.problem.hidden_n:
        validate_compact_fast_params(params)
    return params


def build_signal_factory(condition: BenchmarkCondition, preset: BenchmarkPreset) -> tuple[SignalFactory, float]:
    if condition.tier == 'full-support':
        n = preset.problem.full_n

        def raw_sampler(rng: np.random.Generator) -> SignalLike:
            return generate_full_support_signal(
                condition.signal_family,
                n,
                preset.problem.k,
                rng,
                family_parameter=condition.family_parameter,
                noise_model=condition.noise_model,
                perturbation_strength=condition.perturbation_strength,
            )
    else:
        n = preset.problem.hidden_n

        def raw_sampler(rng: np.random.Generator) -> SignalLike:
            return generate_dimensionally_hidden_signal(
                condition.signal_family,
                n,
                preset.problem.k,
                rng,
                family_parameter=condition.family_parameter,
                noise_model=condition.noise_model,
                perturbation_strength=condition.perturbation_strength,
                active_multiplier=DEFAULT_ACTIVE_SET_MULTIPLIER,
            )

    scale = analytical_rms_calibration_scale(condition.perturbation_strength)

    def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> SignalLike:
        del params
        return scale_signal(raw_sampler(rng), scale)

    return factory, scale


def summarize(rows: list[dict[str, object]]) -> dict[str, float]:
    return {
        'trial_count': float(len(rows)),
        'mean_r': mean_value(rows, 'normalized_l2_over_tail'),
        'median_r': float(median(float(row['normalized_l2_over_tail']) for row in rows)),
        'max_r': max(float(row['normalized_l2_over_tail']) for row in rows),
        'success_rate_r_le_2': float(mean(float(float(row['normalized_l2_over_tail']) <= 2.0) for row in rows)),
        'mean_support_recall': mean_value(rows, 'support_recall'),
        'mean_support_precision': mean_value(rows, 'support_precision'),
        'mean_support_f1': mean_value(rows, 'support_f1'),
        'mean_signal_l2_norm': mean_value(rows, 'signal_l2_norm'),
        'mean_total_time_seconds': mean_value(rows, 'total_time_seconds'),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    preset = DEFAULT_BENCHMARK
    all_rows: list[dict[str, object]] = []
    condition_summaries: list[dict[str, object]] = []
    started = perf_counter()

    full_params = build_params(preset.problem.full_n, preset)
    hidden_params = build_params(preset.problem.hidden_n, preset)
    full_measurements = measurement_breakdown(full_params)
    hidden_measurements = measurement_breakdown(hidden_params)

    for condition_index, condition in enumerate(preset.conditions):
        problem_n = preset.problem.full_n if condition.tier == 'full-support' else preset.problem.hidden_n
        execution_tier = REFERENCE_EXECUTION_TIER if condition.tier == 'full-support' else COMPACT_FAST_EXECUTION_TIER
        params = build_params(problem_n, preset)
        signal_factory, calibration_scale = build_signal_factory(condition, preset)
        rows = run_parameter_grid(
            [params],
            signal_factory,
            signal_seeds=preset.execution.signal_seeds,
            base_plan_seed=preset.execution.base_plan_seed + 100 * condition_index,
            include_timing=True,
            execution_tier=execution_tier,
        )
        summary = summarize(rows)
        condition_summaries.append({
            'condition_id': condition.condition_id,
            'tier': condition.tier,
            'signal_family': condition.signal_family,
            'family_parameter': condition.family_parameter,
            'noise_model': condition.noise_model,
            'perturbation_strength': condition.perturbation_strength,
            'calibration_seed': condition.calibration_seed,
            'calibration_mode': 'analytical-rms',
            'calibration_scale': calibration_scale,
            **summary,
        })
        for row in rows:
            row.update(
                {
                    'condition_id': condition.condition_id,
                    'benchmark_tier': condition.tier,
                    'manuscript_signal_family': condition.signal_family,
                    'family_parameter': condition.family_parameter,
                    'noise_model': condition.noise_model,
                    'perturbation_strength': condition.perturbation_strength,
                    'calibration_scale': calibration_scale,
                    'calibration_mode': 'analytical-rms',
                    'active_multiplier': DEFAULT_ACTIVE_SET_MULTIPLIER if condition.tier == 'dimensionally-hidden' else '',
                }
            )
        all_rows.extend(rows)

    wall_clock_seconds = perf_counter() - started
    output = Path(__file__).resolve().parents[2] / 'results/fischer2025-manuscript-minimal-benchmark.csv'
    write_csv(output, all_rows)

    setup_section = {
        'benchmark_name': 'fischer2025-manuscript-minimal-benchmark',
        'condition_count': len(preset.conditions),
        'trial_rows': len(all_rows),
        'signal_seed_start': preset.execution.signal_seeds[0],
        'signal_seed_end': preset.execution.signal_seeds[-1],
        'base_plan_seed': preset.execution.base_plan_seed,
        'calibration_mode': 'analytical-rms',
        'full_support_execution_tier': REFERENCE_EXECUTION_TIER,
        'hidden_execution_tier': COMPACT_FAST_EXECUTION_TIER,
    }
    problem_section = {
        'full_n': preset.problem.full_n,
        'hidden_n': preset.problem.hidden_n,
        'k': preset.problem.k,
        'hidden_active_multiplier': DEFAULT_ACTIVE_SET_MULTIPLIER,
        'hidden_active_size': DEFAULT_ACTIVE_SET_MULTIPLIER * preset.problem.k,
        'epsilon': preset.problem.epsilon,
    }
    algorithm_section = {
        'd_hash': preset.algorithm.d_hash,
        'coding_scheme': preset.algorithm.coding_scheme,
        'alpha_bucket': preset.algorithm.alpha_bucket,
        'alpha_signature': preset.algorithm.alpha_signature,
        'structured_redundancy_factor': preset.algorithm.structured_redundancy_factor,
        'structured_min_symbol_errors': preset.algorithm.structured_min_symbol_errors,
        'structured_min_inner_distance': preset.algorithm.structured_min_inner_distance,
        'alpha_count_sketch': preset.algorithm.alpha_count_sketch,
        'count_sketch_depth_multiplier': preset.algorithm.count_sketch_depth_multiplier,
        'theta_accept': preset.algorithm.theta_accept,
        'beta_output': preset.algorithm.beta_output,
        'alpha_sample': preset.algorithm.alpha_sample,
        'c0': preset.algorithm.c0,
        'tail_estimation_model': preset.algorithm.tail_estimation_model,
        'tail_repetitions': preset.algorithm.tail_repetitions,
        'decode_max_distance_fraction': preset.algorithm.decode_max_distance_fraction,
        'compute_code_distance_diagnostics': preset.algorithm.compute_code_distance_diagnostics,
    }
    measurement_section = {
        'full_c_constant': c_constant(full_params),
        'full_measurement_count': measurement_count(full_params),
        'full_bucket_measurements': full_measurements['bucket_measurements'],
        'full_count_sketch_measurements': full_measurements['count_sketch_measurements'],
        'full_tail_measurements': full_measurements['tail_measurements'],
        'hidden_c_constant': c_constant(hidden_params),
        'hidden_measurement_count': measurement_count(hidden_params),
        'hidden_bucket_measurements': hidden_measurements['bucket_measurements'],
        'hidden_count_sketch_measurements': hidden_measurements['count_sketch_measurements'],
        'hidden_tail_measurements': hidden_measurements['tail_measurements'],
        'full_output_cap': full_params.output_cap,
        'hidden_output_cap': hidden_params.output_cap,
    }

    full_rows = [row for row in all_rows if row['benchmark_tier'] == 'full-support']
    hidden_rows = [row for row in all_rows if row['benchmark_tier'] == 'dimensionally-hidden']
    full_summary = summarize(full_rows)
    hidden_summary = summarize(hidden_rows)
    overall_summary = summarize(all_rows)
    recovery_section = {
        'overall_r_mean': overall_summary['mean_r'],
        'overall_r_median': overall_summary['median_r'],
        'overall_r_p90': quantile(all_rows, 'normalized_l2_over_tail', 0.9),
        'overall_r_max': overall_summary['max_r'],
        'overall_success_rate_r_le_2': overall_summary['success_rate_r_le_2'],
        'overall_support_recall_mean': overall_summary['mean_support_recall'],
        'overall_support_precision_mean': overall_summary['mean_support_precision'],
        'overall_support_f1_mean': overall_summary['mean_support_f1'],
        'overall_signal_l2_norm_mean': overall_summary['mean_signal_l2_norm'],
        'full_support_r_mean': full_summary['mean_r'],
        'full_support_success_rate_r_le_2': full_summary['success_rate_r_le_2'],
        'hidden_r_mean': hidden_summary['mean_r'],
        'hidden_success_rate_r_le_2': hidden_summary['success_rate_r_le_2'],
    }
    timing_section = {
        'overall_total_time_seconds_mean': overall_summary['mean_total_time_seconds'],
        'full_support_total_time_seconds_mean': full_summary['mean_total_time_seconds'],
        'hidden_total_time_seconds_mean': hidden_summary['mean_total_time_seconds'],
        'wall_clock_seconds': wall_clock_seconds,
        'wall_clock_seconds_per_trial': wall_clock_seconds / len(all_rows),
    }

    print_section('setup', setup_section)
    print_section('problem', problem_section)
    print_section('algorithm', algorithm_section)
    print_section('measurements', measurement_section)
    print_section('recovery', recovery_section)
    print_section('timing', timing_section)

    for condition_summary in condition_summaries:
        label = condition_label(BenchmarkCondition(
            condition_id=str(condition_summary['condition_id']),
            tier=str(condition_summary['tier']),
            signal_family=str(condition_summary['signal_family']),
            family_parameter=float(condition_summary['family_parameter']),
            noise_model=str(condition_summary['noise_model']),
            perturbation_strength=float(condition_summary['perturbation_strength']),
            calibration_seed=int(condition_summary['calibration_seed']),
        ))
        print_section(
            f'condition {label}',
            {
                'tier': condition_summary['tier'],
                'family_parameter': condition_summary['family_parameter'],
                'noise_model': condition_summary['noise_model'],
                'perturbation_strength': condition_summary['perturbation_strength'],
                'calibration_seed': condition_summary['calibration_seed'],
                'calibration_mode': condition_summary['calibration_mode'],
                'calibration_scale': condition_summary['calibration_scale'],
                'c_constant': c_constant(build_params(preset.problem.full_n if condition_summary['tier'] == 'full-support' else preset.problem.hidden_n, preset)),
                'trial_count': int(condition_summary['trial_count']),
                'r_mean': condition_summary['mean_r'],
                'r_median': condition_summary['median_r'],
                'r_max': condition_summary['max_r'],
                'success_rate_r_le_2': condition_summary['success_rate_r_le_2'],
                'support_recall_mean': condition_summary['mean_support_recall'],
                'support_precision_mean': condition_summary['mean_support_precision'],
                'support_f1_mean': condition_summary['mean_support_f1'],
                'signal_l2_norm_mean': condition_summary['mean_signal_l2_norm'],
                'total_time_seconds_mean': condition_summary['mean_total_time_seconds'],
            },
        )

    print(f'wrote {len(all_rows)} trial rows to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
