from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np

from .compact_fast import (
    COMPACT_FAST_EXECUTION_TIER,
    REFERENCE_EXECUTION_TIER,
    validate_compact_fast_params,
    validate_compact_fast_plan,
    validate_compact_fast_signal,
    validate_execution_tier,
)
from .fischer2025 import Fischer2025Parameters, Fischer2025Plan, RecoveryDiagnostics, RecoveryResult
from .indexing import as_index_array
from .signals import SparseSignal

SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], np.ndarray | SparseSignal]


def measurement_breakdown(params: Fischer2025Parameters) -> dict[str, int]:
    bucket_measurements = params.bucket_count * params.signature_length
    count_sketch_measurements = params.count_sketch_width * params.count_sketch_depth
    tail_measurements = params.tail_repetitions
    return {
        'bucket_measurements': bucket_measurements,
        'count_sketch_measurements': count_sketch_measurements,
        'tail_measurements': tail_measurements,
        'measurement_count': bucket_measurements + count_sketch_measurements + tail_measurements,
    }


def measurement_count(params: Fischer2025Parameters) -> int:
    return int(measurement_breakdown(params)['measurement_count'])


def estimate_decoder_work(params: Fischer2025Parameters, diagnostics: RecoveryDiagnostics) -> int:
    if diagnostics.coding_scheme == 'structured-balanced':
        return int(diagnostics.bucket_pops * params.signature_length * max(1, math.ceil(math.log2(max(params.n, 2)))))
    return int(diagnostics.bucket_pops * params.signature_length + diagnostics.count_sketch_queries * params.count_sketch_depth)


def top_k_support(vector: np.ndarray | SparseSignal, k: int) -> np.ndarray:
    if isinstance(vector, SparseSignal):
        return vector.top_k_support(k)
    values = np.asarray(vector, dtype=float)
    if k <= 0:
        return np.array([], dtype=np.int32)
    k = min(k, values.size)
    order = np.argsort(np.abs(values), kind='stable')
    return np.sort(order[-k:].astype(np.int32))


def best_k_tail_norm(vector: np.ndarray | SparseSignal, k: int) -> float:
    if isinstance(vector, SparseSignal):
        return vector.best_k_tail_norm(k)
    values = np.asarray(vector, dtype=float)
    if k <= 0:
        return float(np.linalg.norm(values))
    if k >= values.size:
        return 0.0
    order = np.argsort(np.abs(values), kind='stable')
    return float(np.linalg.norm(values[order[:-k]]))


def _support_value_dict(vector: np.ndarray | SparseSignal, support: np.ndarray) -> dict[int, float]:
    indices = as_index_array(support, n=vector.n if isinstance(vector, SparseSignal) else np.asarray(vector).shape[0])
    if isinstance(vector, SparseSignal):
        lookup = {int(index): float(value) for index, value in zip(vector.support.tolist(), vector.values.tolist(), strict=True)}
        return {int(index): lookup.get(int(index), 0.0) for index in indices.tolist()}

    values = np.asarray(vector, dtype=float)
    return {int(index): float(values[int(index)]) for index in indices.tolist()}


def top_k_value_relative_l2_error(vector: np.ndarray | SparseSignal, result: RecoveryResult, k: int) -> float:
    true_support = top_k_support(vector, k)
    if true_support.size == 0:
        return 0.0

    truth = _support_value_dict(vector, true_support)
    estimate = {int(index): float(value) for index, value in zip(result.support.tolist(), result.values.tolist(), strict=True)}

    truth_values = np.array([truth[int(index)] for index in true_support.tolist()], dtype=float)
    estimate_values = np.array([estimate.get(int(index), 0.0) for index in true_support.tolist()], dtype=float)
    denominator = float(np.linalg.norm(truth_values))
    if denominator == 0.0:
        return 0.0
    return float(np.linalg.norm(truth_values - estimate_values) / denominator)


def evaluate_recovery(vector: np.ndarray | SparseSignal, result: RecoveryResult, k: int) -> dict[str, float | int | bool]:
    if isinstance(vector, SparseSignal):
        error_norm = vector.error_norm_against(result.support, result.values)
        tail_norm = vector.best_k_tail_norm(k)
        true_support = set(vector.top_k_support(k).tolist())
        exact_recovery = vector.allclose(result.support, result.values, atol=1e-8, rtol=1e-6)
    else:
        values = np.asarray(vector, dtype=float)
        dense = result.to_dense(values.size)
        error_norm = float(np.linalg.norm(values - dense))
        tail_norm = best_k_tail_norm(values, k)
        true_support = set(top_k_support(values, k).tolist())
        exact_recovery = bool(np.allclose(values, dense, atol=1e-8, rtol=1e-6))

    recovered_support = set(result.support.tolist())
    overlap = len(recovered_support & true_support)

    if true_support:
        support_recall = overlap / len(true_support)
    else:
        support_recall = 1.0

    if recovered_support:
        support_precision = overlap / len(recovered_support)
    else:
        support_precision = 1.0

    if support_precision + support_recall == 0.0:
        support_f1 = 0.0
    else:
        support_f1 = 2.0 * support_precision * support_recall / (support_precision + support_recall)

    if tail_norm == 0.0:
        normalized = 0.0 if exact_recovery else math.inf
    else:
        normalized = error_norm / tail_norm

    top_k_value_error = top_k_value_relative_l2_error(vector, result, k)

    return {
        'error_norm': error_norm,
        'tail_norm': tail_norm,
        'normalized_l2_over_tail': normalized,
        'top_k_value_relative_l2_error': top_k_value_error,
        'support_recall': support_recall,
        'support_precision': support_precision,
        'support_f1': support_f1,
        'support_overlap': overlap,
        'estimate_size': int(result.support.size),
        'candidate_count': int(result.candidate_support.size),
        'exact_recovery': exact_recovery,
        'exact_support_recovery': recovered_support == true_support,
    }


def expand_parameter_grid(
    base_params: Fischer2025Parameters,
    grid: dict[str, Sequence[int | float | bool]],
) -> list[Fischer2025Parameters]:
    if not grid:
        return [base_params]
    names = list(grid)
    variants: list[Fischer2025Parameters] = []
    for values in product(*(grid[name] for name in names)):
        overrides = dict(zip(names, values, strict=True))
        variants.append(replace(base_params, **overrides))
    return variants


def run_parameter_grid(
    parameter_sets: Sequence[Fischer2025Parameters],
    signal_factory: SignalFactory,
    signal_seeds: Iterable[int],
    *,
    base_plan_seed: int = 0,
    include_timing: bool = False,
    execution_tier: str = REFERENCE_EXECUTION_TIER,
) -> list[dict[str, float | int | bool | str]]:
    validate_execution_tier(execution_tier)
    if execution_tier == COMPACT_FAST_EXECUTION_TIER:
        for params in parameter_sets:
            validate_compact_fast_params(params)

    rows: list[dict[str, float | int | bool | str]] = []
    for trial_index, signal_seed in enumerate(signal_seeds):
        for param_index, params in enumerate(parameter_sets):
            signal_rng = np.random.default_rng(signal_seed)
            signal = signal_factory(params, signal_rng)
            if execution_tier == COMPACT_FAST_EXECUTION_TIER:
                signal = validate_compact_fast_signal(signal, params)

            if isinstance(signal, SparseSignal):
                if signal.n != params.n:
                    raise ValueError(f'signal factory returned sparse signal length {signal.n}, expected {params.n}')
                signal_representation = 'sparse'
                signal_nnz: int | str = signal.nnz
                signal_l2_norm = signal.l2_norm()
            else:
                signal = np.asarray(signal, dtype=float)
                if signal.shape != (params.n,):
                    raise ValueError(f'signal factory returned shape {signal.shape}, expected {(params.n,)}')
                signal_representation = 'dense'
                signal_nnz = ''
                signal_l2_norm = float(np.linalg.norm(signal))

            plan_seed = base_plan_seed + trial_index * max(1, len(parameter_sets)) + param_index
            plan = Fischer2025Plan.random(params, seed=plan_seed)
            if execution_tier == COMPACT_FAST_EXECUTION_TIER:
                validate_compact_fast_plan(plan)
            codewords_materialized = getattr(plan.codebook, 'codewords', None) is not None
            count_sketch_materialized = plan.count_sketch.is_materialized
            tail_estimator_materialized = plan.tail_estimator.is_materialized
            seed_only_plan = not count_sketch_materialized and not tail_estimator_materialized and not codewords_materialized

            if include_timing:
                measure_start = perf_counter()
                measurement = plan.measure_signal(signal)
                measure_time_seconds = perf_counter() - measure_start

                recover_start = perf_counter()
                result = plan.recover(measurement)
                recover_time_seconds = perf_counter() - recover_start
            else:
                measurement = plan.measure_signal(signal)
                result = plan.recover(measurement)
                measure_time_seconds = 0.0
                recover_time_seconds = 0.0

            metrics = evaluate_recovery(signal, result, params.k)
            measurement_metrics = measurement_breakdown(params)
            decoder_work = estimate_decoder_work(params, result.diagnostics)
            candidate_fraction = float(result.candidate_support.size / params.n)
            query_fraction = float(result.diagnostics.count_sketch_queries / params.n)
            bucket_pop_factor = float(result.diagnostics.bucket_pops / params.bucket_count)

            row: dict[str, float | int | bool | str] = {
                'execution_tier': execution_tier,
                'signal_seed': signal_seed,
                'plan_seed': plan_seed,
                'signal_representation': signal_representation,
                'signal_nnz': signal_nnz,
                'signal_l2_norm': signal_l2_norm,
                'count_sketch_materialized': count_sketch_materialized,
                'tail_estimator_materialized': tail_estimator_materialized,
                'codewords_materialized': codewords_materialized,
                'seed_only_plan': seed_only_plan,
                **params.as_dict(),
                **measurement_metrics,
                **metrics,
                'decoder_work': decoder_work,
                'candidate_fraction': candidate_fraction,
                'query_fraction': query_fraction,
                'bucket_pop_factor': bucket_pop_factor,
                'measure_time_seconds': measure_time_seconds,
                'recover_time_seconds': recover_time_seconds,
                'total_time_seconds': measure_time_seconds + recover_time_seconds,
                'bucket_pops': result.diagnostics.bucket_pops,
                'accepted_candidates': result.diagnostics.accepted_candidates,
                'invalid_decodes': result.diagnostics.invalid_decodes,
                'duplicate_candidates': result.diagnostics.duplicate_candidates,
                'below_threshold': result.diagnostics.below_threshold,
                'count_sketch_queries': result.diagnostics.count_sketch_queries,
                'acceptance_threshold': result.diagnostics.acceptance_threshold,
                'tail_estimate_total': result.diagnostics.tail_estimate_total,
                'tail_estimate_per_k': result.diagnostics.tail_estimate_per_k,
                'max_queue_size': result.diagnostics.max_queue_size,
                'coding_scheme': result.diagnostics.coding_scheme,
                'codebook_min_distance': result.diagnostics.codebook_min_distance,
                'tail_block_hit_probability': result.diagnostics.tail_block_hit_probability,
            }
            rows.append(row)
    return rows
