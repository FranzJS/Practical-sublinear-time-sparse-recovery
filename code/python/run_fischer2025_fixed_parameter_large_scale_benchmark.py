#!/usr/bin/env python3
from __future__ import annotations

"""Run a report-oriented large-scale benchmark with fixed algorithm parameters.

This script intentionally locks the Fischer2025 algorithmic parameters to the
current defaults in `run_fischer2025_compact_signal_experiment.py` and varies
only the signal-family settings. The benchmark is organized into four groups:

1. `compact-core`: all compact sparse families across multiple family-specific
   profiles on three scales up to `n=10**10`, `k=10_000`.
2. `compact-max`: one report profile per compact family at the requested
   maximum ambient dimension `n=10**12`, `k=10_000`.
3. `compact-ultra-k`: selected archetypal compact families at `k=100_000`.
4. `dense-gaussian-reference`: an exact-sparse head plus coordinate-wise
   Gaussian noise, run in the dense reference tier and capped at `n=10**5`
   because the current dense measurement path is linear in `n`.

The output directory contains a pre-run benchmark plan, a planned-condition
inventory, trial-level CSV data, aggregated summaries, and a markdown report.
The goal is to make later arXiv-report preparation reproducible without
re-running design logic by hand.
"""

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any, Callable

import numpy as np

from fastcs.compact_fast import (
    COMPACT_FAST_EXECUTION_TIER,
    REFERENCE_EXECUTION_TIER,
    compact_fast_runtime_contract,
    validate_compact_fast_params,
)
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import (
    SparseSignal,
    gaussian_tail_std_for_separation,
    generate_compressible_two_block_gaussian_cloud_signal_model,
    generate_compressible_two_block_signal_model,
    generate_crowded_shoulder_signal_model,
    generate_exact_sparse_signal_model,
    generate_multiscale_block_signal_model,
    generate_sparse_plus_gaussian_tail_signal,
    generate_underestimated_k_flat_signal_model,
    generate_underestimated_k_signal_model,
)
from fastcs.study import measurement_breakdown, measurement_count, run_parameter_grid
from run_fischer2025_compact_signal_experiment import DEFAULT_EXPERIMENT, scheduled_count_sketch_depth

SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], np.ndarray | SparseSignal]
Scalar = int | float | bool | str
Row = dict[str, Scalar]

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMETER_SOURCE = REPO_ROOT / 'code/python/run_fischer2025_compact_signal_experiment.py'
STUDY_ROOT = REPO_ROOT / 'results/fischer2025-fixed-parameter-large-scale-benchmark-study'
TARGET_RUNTIME_HOURS = 8.0
TARGET_SIGNAL_L2_NORM = float(DEFAULT_EXPERIMENT.signal.target_signal_l2_norm)

FAMILY_LABELS = {
    'exact-sparse-model': 'exact sparse',
    'compressible-two-block-model': 'compressible two-block',
    'compressible-two-block-gaussian-cloud-model': 'compressible two-block + sparse Gaussian cloud',
    'underestimated-k-model': 'underestimated-k geometric shoulder',
    'underestimated-k-flat-model': 'underestimated-k flat shoulder',
    'crowded-shoulder-model': 'crowded shoulder',
    'multiscale-block-model': 'multiscale block',
    'dense-gaussian-reference': 'exact sparse + coordinate-wise Gaussian tail',
}


@dataclass(frozen=True)
class ScaleSpec:
    scale_id: str
    n: int
    k: int
    signal_seeds: tuple[int, ...]
    sketch_seeds: tuple[int, ...]
    notes: str

    @property
    def trial_count(self) -> int:
        return len(self.signal_seeds) * len(self.sketch_seeds)


@dataclass(frozen=True)
class SignalProfile:
    profile_name: str
    profile_class: str
    description: str
    signal_params: dict[str, Scalar]
    selected_for_max_scale: bool = False
    selected_for_ultra_k: bool = False


@dataclass(frozen=True)
class BenchmarkCondition:
    condition_id: str
    benchmark_group: str
    signal_family: str
    family_label: str
    profile_name: str
    profile_class: str
    profile_description: str
    scale: ScaleSpec
    execution_tier: str
    signal_params: dict[str, Scalar]
    expected_signal_nnz: int
    measurement_count_value: int
    measurement_breakdown_value: dict[str, int]
    c_constant: float
    estimated_trial_seconds: float
    estimated_condition_seconds: float


@dataclass(frozen=True)
class OutputPaths:
    run_dir: Path
    data_dir: Path
    benchmark_plan_json: Path
    planned_conditions_csv: Path
    trials_csv: Path
    condition_summary_csv: Path
    family_scale_leaderboard_csv: Path
    run_metadata_json: Path
    benchmark_report_md: Path
    progress_json: Path


COMPACT_CORE_SCALES = (
    ScaleSpec(
        scale_id='core-n1e6-k1e3',
        n=10**6,
        k=1_000,
        signal_seeds=(101, 102, 103),
        sketch_seeds=(7001, 7002),
        notes='Compact baseline scale with enough repetitions to expose variance before entering the largest regimes.',
    ),
    ScaleSpec(
        scale_id='core-n1e8-k1e4',
        n=10**8,
        k=10_000,
        signal_seeds=(111, 112),
        sketch_seeds=(7011, 7012),
        notes='First large-scale compact setting at the report-relevant k=10_000 level.',
    ),
    ScaleSpec(
        scale_id='core-n1e10-k1e4',
        n=10**10,
        k=10_000,
        signal_seeds=(121, 122),
        sketch_seeds=(7021,),
        notes='Large ambient-dimension compact setting with fixed k=10_000 and a reduced repetition count for runtime control.',
    ),
)

COMPACT_MAX_SCALE = ScaleSpec(
    scale_id='max-n1e12-k1e4',
    n=10**12,
    k=10_000,
    signal_seeds=(131, 132),
    sketch_seeds=(7031,),
    notes='Requested maximum ambient dimension. Only one report profile per compact family is run here to stay within the wall-clock budget.',
)

COMPACT_ULTRA_K_SCALES = (
    ScaleSpec(
        scale_id='ultra-n1e10-k1e5',
        n=10**10,
        k=100_000,
        signal_seeds=(141,),
        sketch_seeds=(7041,),
        notes='Selected ultra-k stress case for families whose support remains compact enough to benchmark at k=100_000.',
    ),
    ScaleSpec(
        scale_id='ultra-n1e12-k1e5',
        n=10**12,
        k=100_000,
        signal_seeds=(142,),
        sketch_seeds=(7042,),
        notes='Maximum-n selected ultra-k stress case. Restricted to a small set of archetypal compact families.',
    ),
)

DENSE_GAUSSIAN_SCALES = (
    ScaleSpec(
        scale_id='dense-n1e5-k1e3',
        n=10**5,
        k=1_000,
        signal_seeds=(201, 202, 203),
        sketch_seeds=(7101,),
        notes='Dense Gaussian reference tier capped at n=10^5 because measurement cost is linear in n for this family.',
    ),
)


def with_target_norm(signal_params: dict[str, Scalar]) -> dict[str, Scalar]:
    return {**signal_params, 'target_signal_l2_norm': TARGET_SIGNAL_L2_NORM}


COMPACT_PROFILES: dict[str, tuple[SignalProfile, ...]] = {
    'exact-sparse-model': (
        SignalProfile(
            profile_name='flat',
            profile_class='baseline',
            description='Equal-magnitude exact sparse baseline after final L2 normalization.',
            signal_params=with_target_norm({'amplitude_low': 1.0, 'amplitude_high': 1.0}),
        ),
        SignalProfile(
            profile_name='moderate-range',
            profile_class='nominal',
            description='Exact sparse profile with moderate coefficient spread; used as the report-scale exact-sparse setting.',
            signal_params=with_target_norm({'amplitude_low': 0.5, 'amplitude_high': 1.5}),
            selected_for_max_scale=True,
            selected_for_ultra_k=True,
        ),
        SignalProfile(
            profile_name='wide-range',
            profile_class='stress',
            description='Exact sparse profile with a wider coefficient range to stress value estimation under normalization.',
            signal_params=with_target_norm({'amplitude_low': 0.25, 'amplitude_high': 2.5}),
        ),
    ),
    'compressible-two-block-model': (
        SignalProfile(
            profile_name='mild-shoulder',
            profile_class='baseline',
            description='Geometric two-block tail that decays relatively quickly and stays clearly below the head.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_ratio': 0.6, 'shoulder_decay': 0.90}),
        ),
        SignalProfile(
            profile_name='current-shoulder',
            profile_class='nominal',
            description='Current compact-experiment shoulder profile, used as the report-scale representative for the basic compressible family.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'shoulder_decay': float(DEFAULT_EXPERIMENT.signal.shoulder_decay),
                }
            ),
            selected_for_max_scale=True,
            selected_for_ultra_k=True,
        ),
        SignalProfile(
            profile_name='hard-shoulder',
            profile_class='stress',
            description='Slowly decaying high-amplitude shoulder that keeps many near-head coordinates active.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_ratio': 0.92, 'shoulder_decay': 0.985}),
        ),
    ),
    'compressible-two-block-gaussian-cloud-model': (
        SignalProfile(
            profile_name='moderate-cloud',
            profile_class='nominal',
            description='Two-block signal with a moderate sparse Gaussian cloud; chosen as the max-scale Gaussian-cloud representative to keep runtime bounded.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'shoulder_decay': float(DEFAULT_EXPERIMENT.signal.shoulder_decay),
                    'noise_fraction': 0.4,
                    'noise_support_log_factor': 0.25,
                }
            ),
            selected_for_max_scale=True,
        ),
        SignalProfile(
            profile_name='current-heavy-cloud',
            profile_class='stress',
            description='Current compact-experiment sparse Gaussian cloud profile, retained as a demanding but still compact stress test on the core scales.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'shoulder_decay': float(DEFAULT_EXPERIMENT.signal.shoulder_decay),
                    'noise_fraction': float(DEFAULT_EXPERIMENT.signal.noise_fraction),
                    'noise_support_log_factor': float(DEFAULT_EXPERIMENT.signal.noise_support_log_factor),
                }
            ),
        ),
    ),
    'underestimated-k-model': (
        SignalProfile(
            profile_name='moderate-underestimate',
            profile_class='baseline',
            description='Longer geometric shoulder with moderate total support and a non-negligible terminal amplitude.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': 0.75,
                    'total_support_factor': 3,
                    'shoulder_end_ratio': 0.10,
                }
            ),
        ),
        SignalProfile(
            profile_name='current-underestimate',
            profile_class='nominal',
            description='Current underestimated-k geometric profile from the compact experiment defaults.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'total_support_factor': int(DEFAULT_EXPERIMENT.signal.total_support_factor),
                    'shoulder_end_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_end_ratio),
                }
            ),
            selected_for_max_scale=True,
        ),
        SignalProfile(
            profile_name='long-strong-underestimate',
            profile_class='stress',
            description='Longer and stronger geometric shoulder designed to stress the case where k is materially underestimated.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': 0.90,
                    'total_support_factor': 8,
                    'shoulder_end_ratio': 0.20,
                }
            ),
        ),
    ),
    'underestimated-k-flat-model': (
        SignalProfile(
            profile_name='moderate-flat',
            profile_class='baseline',
            description='Flat underestimated-k shoulder with moderate support inflation.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_ratio': 0.60, 'total_support_factor': 3}),
        ),
        SignalProfile(
            profile_name='current-flat',
            profile_class='nominal',
            description='Current underestimated-k flat profile, chosen as the flat-tail representative for both max-scale and selected k=100_000 tests.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'total_support_factor': int(DEFAULT_EXPERIMENT.signal.total_support_factor),
                }
            ),
            selected_for_max_scale=True,
            selected_for_ultra_k=True,
        ),
        SignalProfile(
            profile_name='long-strong-flat',
            profile_class='stress',
            description='Flat long shoulder with large support inflation and near-head tail magnitude.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_ratio': 0.90, 'total_support_factor': 8}),
        ),
    ),
    'crowded-shoulder-model': (
        SignalProfile(
            profile_name='moderate-crowding',
            profile_class='baseline',
            description='Moderately crowded shoulder band separated from the head by a visible amplitude gap.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_multiplier': 1.5, 'shoulder_gap': 0.8, 'shoulder_jitter': 0.10}),
        ),
        SignalProfile(
            profile_name='current-crowding',
            profile_class='nominal',
            description='Current crowded-shoulder setting from the compact experiment defaults.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'shoulder_multiplier': float(DEFAULT_EXPERIMENT.signal.shoulder_multiplier),
                    'shoulder_gap': float(DEFAULT_EXPERIMENT.signal.shoulder_gap),
                    'shoulder_jitter': float(DEFAULT_EXPERIMENT.signal.shoulder_jitter),
                }
            ),
            selected_for_max_scale=True,
        ),
        SignalProfile(
            profile_name='very-crowded',
            profile_class='stress',
            description='Larger shoulder population packed tightly below the head amplitude band.',
            signal_params=with_target_norm({'head_amplitude': 1.0, 'shoulder_multiplier': 3.0, 'shoulder_gap': 0.25, 'shoulder_jitter': 0.10}),
        ),
    ),
    'multiscale-block-model': (
        SignalProfile(
            profile_name='moderate-multiscale',
            profile_class='baseline',
            description='Three-block multiscale profile with moderate separation across blocks.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'total_support_factor': 3,
                    'shoulder_ratio': 0.70,
                    'shoulder_end_ratio': 0.25,
                }
            ),
        ),
        SignalProfile(
            profile_name='current-multiscale',
            profile_class='nominal',
            description='Multiscale profile using the current compact default scale parameters.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'total_support_factor': int(DEFAULT_EXPERIMENT.signal.total_support_factor),
                    'shoulder_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_ratio),
                    'shoulder_end_ratio': float(DEFAULT_EXPERIMENT.signal.shoulder_end_ratio),
                }
            ),
            selected_for_max_scale=True,
        ),
        SignalProfile(
            profile_name='long-strong-multiscale',
            profile_class='stress',
            description='Eight-block multiscale profile whose last block remains substantially above the noise floor.',
            signal_params=with_target_norm(
                {
                    'head_amplitude': 1.0,
                    'total_support_factor': 8,
                    'shoulder_ratio': 0.90,
                    'shoulder_end_ratio': 0.20,
                }
            ),
        ),
    ),
}


DENSE_GAUSSIAN_PROFILES = (
    SignalProfile(
        profile_name='separation-12',
        profile_class='baseline',
        description='Exact-sparse head plus dense coordinate-wise Gaussian noise with target head-vs-tail separation 12.',
        signal_params=with_target_norm({'head_amplitude': 1.0, 'target_separation': 12.0}),
    ),
    SignalProfile(
        profile_name='separation-8',
        profile_class='nominal',
        description='Dense Gaussian reference with target separation 8; this is the report-scale dense comparison.',
        signal_params=with_target_norm({'head_amplitude': 1.0, 'target_separation': 8.0}),
    ),
    SignalProfile(
        profile_name='separation-6',
        profile_class='stress',
        description='Dense Gaussian reference with target separation 6, giving a materially stronger dense background.',
        signal_params=with_target_norm({'head_amplitude': 1.0, 'target_separation': 6.0}),
    ),
)


def slug_float(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace('.', 'p')


def slug_text(text: str) -> str:
    return text.replace('_', '-').replace('.', '-').replace('/', '-').replace(' ', '-').lower()


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    return float(np.quantile(np.asarray(values, dtype=float), q))


def c_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / (params.k * math.log2(max(params.n, 2))))


def normalize_dense_to_l2_norm(vector: np.ndarray, target_l2_norm: float) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(target_l2_norm) or target_l2_norm <= 0.0:
        raise ValueError('target_l2_norm must be positive and finite')
    if norm == 0.0:
        raise ValueError('cannot normalize a zero vector')
    if norm == target_l2_norm:
        return values
    return values * (target_l2_norm / norm)


def sha256_of_path(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def safe_git_output(repo_root: Path, *args: str) -> str | None:
    completed = subprocess.run(
        ['git', *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def gather_repo_metadata(repo_root: Path) -> dict[str, Scalar | None]:
    status = safe_git_output(repo_root, 'status', '--short')
    return {
        'git_commit': safe_git_output(repo_root, 'rev-parse', 'HEAD'),
        'git_branch': safe_git_output(repo_root, 'rev-parse', '--abbrev-ref', 'HEAD'),
        'git_is_dirty': bool(status),
        'git_status_short': status,
    }


def build_fixed_params(n: int, k: int) -> Fischer2025Parameters:
    algorithm = DEFAULT_EXPERIMENT.algorithm
    params = Fischer2025Parameters(
        n=n,
        k=k,
        epsilon=float(DEFAULT_EXPERIMENT.problem.epsilon),
        d_hash=algorithm.d_hash,
        coding_scheme=algorithm.coding_scheme,
        alpha_bucket=algorithm.alpha_bucket,
        alpha_signature=algorithm.alpha_signature,
        structured_redundancy_factor=algorithm.structured_redundancy_factor,
        structured_min_symbol_errors=algorithm.structured_min_symbol_errors,
        structured_min_inner_distance=algorithm.structured_min_inner_distance,
        alpha_count_sketch=algorithm.alpha_count_sketch,
        count_sketch_depth=scheduled_count_sketch_depth(float(algorithm.count_sketch_depth), n),
        theta_accept=algorithm.theta_accept,
        beta_output=algorithm.beta_output,
        alpha_sample=algorithm.alpha_sample,
        c0=algorithm.c0,
        tail_estimation_model=algorithm.tail_estimation_model,
        tail_repetitions=algorithm.tail_repetitions,
        decode_max_distance_fraction=algorithm.decode_max_distance_fraction,
        compute_code_distance_diagnostics=algorithm.enable_code_distance_diagnostics,
    )
    return params


def validate_algorithm_template() -> None:
    params = build_fixed_params(n=10**6, k=1_000)
    validate_compact_fast_params(params)


def expected_signal_nnz(signal_family: str, signal_params: dict[str, Scalar], n: int, k: int) -> int:
    if signal_family == 'exact-sparse-model':
        return k
    if signal_family == 'compressible-two-block-model':
        return 2 * k
    if signal_family == 'compressible-two-block-gaussian-cloud-model':
        factor = float(signal_params['noise_support_log_factor'])
        cloud = int(math.ceil(factor * k * math.log2(max(n, 2))))
        return min(n, 2 * k + cloud)
    if signal_family == 'underestimated-k-model':
        return int(signal_params['total_support_factor']) * k
    if signal_family == 'underestimated-k-flat-model':
        return int(signal_params['total_support_factor']) * k
    if signal_family == 'crowded-shoulder-model':
        shoulder_count = min(n - k, int(math.ceil(float(signal_params['shoulder_multiplier']) * k)))
        return k + shoulder_count
    if signal_family == 'multiscale-block-model':
        return int(signal_params['total_support_factor']) * k
    if signal_family == 'dense-gaussian-reference':
        return n
    raise ValueError(f'unsupported signal family {signal_family!r}')


def estimate_trial_seconds(
    *,
    signal_family: str,
    execution_tier: str,
    params: Fischer2025Parameters,
    expected_nnz: int,
) -> float:
    signature_work = params.signature_length * expected_nnz
    measurement_work = measurement_count(params)
    if execution_tier == REFERENCE_EXECUTION_TIER:
        estimate = 2.0e-5 * measurement_work + 1.5e-5 * params.n * params.signature_length
    else:
        estimate = 2.0e-5 * (measurement_work + signature_work)
        if signal_family == 'compressible-two-block-gaussian-cloud-model':
            estimate *= 1.15
        if params.k >= 100_000:
            estimate *= 1.10
    return max(0.5, estimate)


def make_condition_id(benchmark_group: str, signal_family: str, profile_name: str, scale: ScaleSpec) -> str:
    family_slug = slug_text(signal_family.replace('-model', ''))
    profile_slug = slug_text(profile_name)
    return f'{benchmark_group}-{family_slug}-{profile_slug}-{scale.scale_id}'


def build_compact_conditions() -> list[BenchmarkCondition]:
    conditions: list[BenchmarkCondition] = []
    for signal_family, profiles in COMPACT_PROFILES.items():
        family_label = FAMILY_LABELS[signal_family]
        for profile in profiles:
            for scale in COMPACT_CORE_SCALES:
                params = build_fixed_params(scale.n, scale.k)
                validate_compact_fast_params(params)
                expected_nnz = expected_signal_nnz(signal_family, profile.signal_params, scale.n, scale.k)
                estimate = estimate_trial_seconds(
                    signal_family=signal_family,
                    execution_tier=COMPACT_FAST_EXECUTION_TIER,
                    params=params,
                    expected_nnz=expected_nnz,
                )
                conditions.append(
                    BenchmarkCondition(
                        condition_id=make_condition_id('compact-core', signal_family, profile.profile_name, scale),
                        benchmark_group='compact-core',
                        signal_family=signal_family,
                        family_label=family_label,
                        profile_name=profile.profile_name,
                        profile_class=profile.profile_class,
                        profile_description=profile.description,
                        scale=scale,
                        execution_tier=COMPACT_FAST_EXECUTION_TIER,
                        signal_params=profile.signal_params,
                        expected_signal_nnz=expected_nnz,
                        measurement_count_value=measurement_count(params),
                        measurement_breakdown_value=measurement_breakdown(params),
                        c_constant=c_constant(params),
                        estimated_trial_seconds=estimate,
                        estimated_condition_seconds=estimate * scale.trial_count,
                    )
                )

        for profile in profiles:
            if not profile.selected_for_max_scale:
                continue
            scale = COMPACT_MAX_SCALE
            params = build_fixed_params(scale.n, scale.k)
            validate_compact_fast_params(params)
            expected_nnz = expected_signal_nnz(signal_family, profile.signal_params, scale.n, scale.k)
            estimate = estimate_trial_seconds(
                signal_family=signal_family,
                execution_tier=COMPACT_FAST_EXECUTION_TIER,
                params=params,
                expected_nnz=expected_nnz,
            )
            conditions.append(
                BenchmarkCondition(
                    condition_id=make_condition_id('compact-max', signal_family, profile.profile_name, scale),
                    benchmark_group='compact-max',
                    signal_family=signal_family,
                    family_label=family_label,
                    profile_name=profile.profile_name,
                    profile_class=profile.profile_class,
                    profile_description=profile.description,
                    scale=scale,
                    execution_tier=COMPACT_FAST_EXECUTION_TIER,
                    signal_params=profile.signal_params,
                    expected_signal_nnz=expected_nnz,
                    measurement_count_value=measurement_count(params),
                    measurement_breakdown_value=measurement_breakdown(params),
                    c_constant=c_constant(params),
                    estimated_trial_seconds=estimate,
                    estimated_condition_seconds=estimate * scale.trial_count,
                )
            )

        for profile in profiles:
            if not profile.selected_for_ultra_k:
                continue
            for scale in COMPACT_ULTRA_K_SCALES:
                params = build_fixed_params(scale.n, scale.k)
                validate_compact_fast_params(params)
                expected_nnz = expected_signal_nnz(signal_family, profile.signal_params, scale.n, scale.k)
                estimate = estimate_trial_seconds(
                    signal_family=signal_family,
                    execution_tier=COMPACT_FAST_EXECUTION_TIER,
                    params=params,
                    expected_nnz=expected_nnz,
                )
                conditions.append(
                    BenchmarkCondition(
                        condition_id=make_condition_id('compact-ultra-k', signal_family, profile.profile_name, scale),
                        benchmark_group='compact-ultra-k',
                        signal_family=signal_family,
                        family_label=family_label,
                        profile_name=profile.profile_name,
                        profile_class=profile.profile_class,
                        profile_description=profile.description,
                        scale=scale,
                        execution_tier=COMPACT_FAST_EXECUTION_TIER,
                        signal_params=profile.signal_params,
                        expected_signal_nnz=expected_nnz,
                        measurement_count_value=measurement_count(params),
                        measurement_breakdown_value=measurement_breakdown(params),
                        c_constant=c_constant(params),
                        estimated_trial_seconds=estimate,
                        estimated_condition_seconds=estimate * scale.trial_count,
                    )
                )
    return conditions


def build_dense_gaussian_conditions() -> list[BenchmarkCondition]:
    conditions: list[BenchmarkCondition] = []
    signal_family = 'dense-gaussian-reference'
    family_label = FAMILY_LABELS[signal_family]
    for profile in DENSE_GAUSSIAN_PROFILES:
        for scale in DENSE_GAUSSIAN_SCALES:
            params = build_fixed_params(scale.n, scale.k)
            expected_nnz = expected_signal_nnz(signal_family, profile.signal_params, scale.n, scale.k)
            estimate = estimate_trial_seconds(
                signal_family=signal_family,
                execution_tier=REFERENCE_EXECUTION_TIER,
                params=params,
                expected_nnz=expected_nnz,
            )
            conditions.append(
                BenchmarkCondition(
                    condition_id=make_condition_id('dense-gaussian-reference', signal_family, profile.profile_name, scale),
                    benchmark_group='dense-gaussian-reference',
                    signal_family=signal_family,
                    family_label=family_label,
                    profile_name=profile.profile_name,
                    profile_class=profile.profile_class,
                    profile_description=profile.description,
                    scale=scale,
                    execution_tier=REFERENCE_EXECUTION_TIER,
                    signal_params=profile.signal_params,
                    expected_signal_nnz=expected_nnz,
                    measurement_count_value=measurement_count(params),
                    measurement_breakdown_value=measurement_breakdown(params),
                    c_constant=c_constant(params),
                    estimated_trial_seconds=estimate,
                    estimated_condition_seconds=estimate * scale.trial_count,
                )
            )
    return conditions


def build_benchmark_conditions() -> list[BenchmarkCondition]:
    conditions = build_compact_conditions() + build_dense_gaussian_conditions()
    group_order = {
        'compact-core': 0,
        'compact-max': 1,
        'compact-ultra-k': 2,
        'dense-gaussian-reference': 3,
    }
    conditions.sort(
        key=lambda condition: (
            group_order[condition.benchmark_group],
            condition.signal_family,
            condition.profile_name,
            condition.scale.n,
            condition.scale.k,
        )
    )
    return conditions


def build_signal_factory(condition: BenchmarkCondition) -> SignalFactory:
    signal_params = condition.signal_params

    def normalize_sparse(signal: SparseSignal) -> SparseSignal:
        return signal.normalized_to_l2_norm(float(signal_params['target_signal_l2_norm']))

    if condition.signal_family == 'exact-sparse-model':
        return lambda params, rng: normalize_sparse(
            generate_exact_sparse_signal_model(
                params.n,
                params.k,
                rng,
                amplitude_low=float(signal_params['amplitude_low']),
                amplitude_high=float(signal_params['amplitude_high']),
            )
        )

    if condition.signal_family == 'compressible-two-block-model':
        return lambda params, rng: normalize_sparse(
            generate_compressible_two_block_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_ratio=float(signal_params['shoulder_ratio']),
                shoulder_decay=float(signal_params['shoulder_decay']),
            )
        )

    if condition.signal_family == 'compressible-two-block-gaussian-cloud-model':
        return lambda params, rng: normalize_sparse(
            generate_compressible_two_block_gaussian_cloud_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_ratio=float(signal_params['shoulder_ratio']),
                shoulder_decay=float(signal_params['shoulder_decay']),
                noise_fraction=float(signal_params['noise_fraction']),
                noise_support_log_factor=float(signal_params['noise_support_log_factor']),
            )
        )

    if condition.signal_family == 'underestimated-k-model':
        return lambda params, rng: normalize_sparse(
            generate_underestimated_k_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=int(signal_params['total_support_factor']),
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_ratio=float(signal_params['shoulder_ratio']),
                shoulder_end_ratio=float(signal_params['shoulder_end_ratio']),
            )
        )

    if condition.signal_family == 'underestimated-k-flat-model':
        return lambda params, rng: normalize_sparse(
            generate_underestimated_k_flat_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=int(signal_params['total_support_factor']),
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_ratio=float(signal_params['shoulder_ratio']),
            )
        )

    if condition.signal_family == 'crowded-shoulder-model':
        return lambda params, rng: normalize_sparse(
            generate_crowded_shoulder_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_multiplier=float(signal_params['shoulder_multiplier']),
                shoulder_gap=float(signal_params['shoulder_gap']),
                shoulder_jitter=float(signal_params['shoulder_jitter']),
            )
        )

    if condition.signal_family == 'multiscale-block-model':
        return lambda params, rng: normalize_sparse(
            generate_multiscale_block_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=int(signal_params['total_support_factor']),
                head_amplitude=float(signal_params['head_amplitude']),
                shoulder_ratio=float(signal_params['shoulder_ratio']),
                shoulder_end_ratio=float(signal_params['shoulder_end_ratio']),
            )
        )

    if condition.signal_family == 'dense-gaussian-reference':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            separation = float(signal_params['target_separation'])
            head_amplitude = float(signal_params['head_amplitude'])
            tail_std = gaussian_tail_std_for_separation(
                params.n,
                params.k,
                head_amplitude=head_amplitude,
                separation=separation,
            )
            vector = generate_sparse_plus_gaussian_tail_signal(
                params.n,
                params.k,
                rng,
                head_amplitude=head_amplitude,
                tail_std=tail_std,
            )
            return normalize_dense_to_l2_norm(vector, float(signal_params['target_signal_l2_norm']))

        return factory

    raise ValueError(f'unsupported signal family {condition.signal_family!r}')


def condition_metadata_row(condition: BenchmarkCondition) -> Row:
    params = build_fixed_params(condition.scale.n, condition.scale.k)
    row: Row = {
        'condition_id': condition.condition_id,
        'benchmark_group': condition.benchmark_group,
        'signal_family': condition.signal_family,
        'family_label': condition.family_label,
        'profile_name': condition.profile_name,
        'profile_class': condition.profile_class,
        'profile_description': condition.profile_description,
        'scale_id': condition.scale.scale_id,
        'scale_notes': condition.scale.notes,
        'signal_seed_count': len(condition.scale.signal_seeds),
        'sketch_seed_count': len(condition.scale.sketch_seeds),
        'planned_trial_count': condition.scale.trial_count,
        'execution_tier': condition.execution_tier,
        'count_sketch_depth_multiplier': float(DEFAULT_EXPERIMENT.algorithm.count_sketch_depth),
        'expected_signal_nnz': condition.expected_signal_nnz,
        'estimated_trial_seconds': condition.estimated_trial_seconds,
        'estimated_condition_seconds': condition.estimated_condition_seconds,
        'c_constant': condition.c_constant,
        'runtime_contract': compact_fast_runtime_contract() if condition.execution_tier == COMPACT_FAST_EXECUTION_TIER else 'dense reference tier; measurement cost is linear in n',
        **params.as_dict(),
        **condition.measurement_breakdown_value,
    }
    row.update(condition.signal_params)
    return row


def run_condition(condition: BenchmarkCondition, *, condition_index: int) -> list[Row]:
    params = build_fixed_params(condition.scale.n, condition.scale.k)
    if condition.execution_tier == COMPACT_FAST_EXECUTION_TIER:
        validate_compact_fast_params(params)
    signal_factory = build_signal_factory(condition)
    metadata = condition_metadata_row(condition)

    rows: list[Row] = []
    for sketch_seed in condition.scale.sketch_seeds:
        condition_rows = run_parameter_grid(
            [params],
            signal_factory,
            signal_seeds=condition.scale.signal_seeds,
            base_plan_seed=sketch_seed * 1_000_000 + condition_index * 10_000,
            include_timing=True,
            execution_tier=condition.execution_tier,
        )
        for row in condition_rows:
            row['sketch_seed'] = sketch_seed
            row['success_r_le_2'] = bool(float(row['normalized_l2_over_tail']) <= 2.0)
            row['condition_id'] = condition.condition_id
            row.update(metadata)
            rows.append(row)
    return rows


def mean_value(rows: list[Row], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def summarize_conditions(rows: list[Row]) -> list[Row]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[str(row['condition_id'])].append(row)

    summaries: list[Row] = []
    for condition_id, group in grouped.items():
        first = group[0]
        ratios = [float(row['normalized_l2_over_tail']) for row in group]
        signal_nnz_values: list[int] = []
        for row in group:
            signal_nnz = row.get('signal_nnz', '')
            if signal_nnz == '':
                signal_nnz_values.append(int(first['expected_signal_nnz']))
            else:
                signal_nnz_values.append(int(signal_nnz))

        summaries.append(
            {
                'condition_id': condition_id,
                'benchmark_group': str(first['benchmark_group']),
                'signal_family': str(first['signal_family']),
                'family_label': str(first['family_label']),
                'profile_name': str(first['profile_name']),
                'profile_class': str(first['profile_class']),
                'profile_description': str(first['profile_description']),
                'scale_id': str(first['scale_id']),
                'scale_notes': str(first['scale_notes']),
                'execution_tier': str(first['execution_tier']),
                'n': int(first['n']),
                'k': int(first['k']),
                'epsilon': float(first['epsilon']),
                'signal_seed_count': int(first['signal_seed_count']),
                'sketch_seed_count': int(first['sketch_seed_count']),
                'trial_count': len(group),
                'expected_signal_nnz': int(first['expected_signal_nnz']),
                'mean_signal_nnz': int(round(mean(signal_nnz_values))),
                'measurement_count': int(first['measurement_count']),
                'bucket_measurements': int(first['bucket_measurements']),
                'count_sketch_measurements': int(first['count_sketch_measurements']),
                'tail_measurements': int(first['tail_measurements']),
                'c_constant': float(first['c_constant']),
                'estimated_trial_seconds': float(first['estimated_trial_seconds']),
                'estimated_condition_seconds': float(first['estimated_condition_seconds']),
                'success_rate': mean_value(group, 'success_r_le_2'),
                'r_mean': float(mean(ratios)),
                'r_median': float(median(ratios)),
                'r_p90': quantile(ratios, 0.9),
                'r_p95': quantile(ratios, 0.95),
                'r_max': max(ratios),
                'support_recall_mean': mean_value(group, 'support_recall'),
                'support_precision_mean': mean_value(group, 'support_precision'),
                'support_f1_mean': mean_value(group, 'support_f1'),
                'top_k_value_relative_l2_error_mean': mean_value(group, 'top_k_value_relative_l2_error'),
                'candidate_fraction_mean': mean_value(group, 'candidate_fraction'),
                'query_fraction_mean': mean_value(group, 'query_fraction'),
                'decoder_work_mean': mean_value(group, 'decoder_work'),
                'measure_time_seconds_mean': mean_value(group, 'measure_time_seconds'),
                'recover_time_seconds_mean': mean_value(group, 'recover_time_seconds'),
                'total_time_seconds_mean': mean_value(group, 'total_time_seconds'),
                'exact_recovery_rate': mean_value(group, 'exact_recovery'),
                'exact_support_recovery_rate': mean_value(group, 'exact_support_recovery'),
            }
        )

    summaries.sort(key=lambda row: (str(row['benchmark_group']), str(row['signal_family']), str(row['profile_name']), int(row['n']), int(row['k'])))
    return summaries


def build_family_scale_leaderboard(condition_summaries: list[Row]) -> list[Row]:
    grouped: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in condition_summaries:
        key = (str(row['benchmark_group']), str(row['signal_family']), str(row['scale_id']))
        grouped[key].append(row)

    leaderboard: list[Row] = []
    for (benchmark_group, signal_family, scale_id), group in grouped.items():
        best = max(group, key=lambda row: (float(row['success_rate']), -float(row['r_p90']), -float(row['r_mean'])))
        leaderboard.append(
            {
                'benchmark_group': benchmark_group,
                'signal_family': signal_family,
                'family_label': str(best['family_label']),
                'scale_id': scale_id,
                'n': int(best['n']),
                'k': int(best['k']),
                'best_condition_id': str(best['condition_id']),
                'best_profile_name': str(best['profile_name']),
                'best_profile_class': str(best['profile_class']),
                'success_rate': float(best['success_rate']),
                'r_median': float(best['r_median']),
                'r_p90': float(best['r_p90']),
                'total_time_seconds_mean': float(best['total_time_seconds_mean']),
            }
        )
    leaderboard.sort(key=lambda row: (str(row['benchmark_group']), str(row['signal_family']), int(row['n']), int(row['k'])))
    return leaderboard


def preferred_field_order(rows: list[Row]) -> list[str]:
    preferred = [
        'condition_id',
        'benchmark_group',
        'signal_family',
        'family_label',
        'profile_name',
        'profile_class',
        'profile_description',
        'scale_id',
        'scale_notes',
        'execution_tier',
        'signal_seed_count',
        'sketch_seed_count',
        'planned_trial_count',
        'signal_seed',
        'sketch_seed',
        'plan_seed',
        'n',
        'k',
        'epsilon',
        'd_hash',
        'coding_scheme',
        'alpha_bucket',
        'alpha_signature',
        'structured_redundancy_factor',
        'structured_min_symbol_errors',
        'structured_min_inner_distance',
        'alpha_count_sketch',
        'count_sketch_depth_multiplier',
        'count_sketch_depth',
        'theta_accept',
        'beta_output',
        'alpha_sample',
        'c0',
        'tail_estimation_model',
        'tail_repetitions',
        'decode_max_distance_fraction',
        'compute_code_distance_diagnostics',
        'measurement_count',
        'bucket_measurements',
        'count_sketch_measurements',
        'tail_measurements',
        'c_constant',
        'expected_signal_nnz',
        'signal_nnz',
        'signal_l2_norm',
        'estimated_trial_seconds',
        'estimated_condition_seconds',
        'success_r_le_2',
        'error_norm',
        'tail_norm',
        'normalized_l2_over_tail',
        'top_k_value_relative_l2_error',
        'support_recall',
        'support_precision',
        'support_f1',
        'estimate_size',
        'candidate_count',
        'exact_recovery',
        'exact_support_recovery',
        'decoder_work',
        'candidate_fraction',
        'query_fraction',
        'bucket_pop_factor',
        'measure_time_seconds',
        'recover_time_seconds',
        'total_time_seconds',
    ]
    seen: list[str] = []
    for key in preferred:
        if any(key in row for row in rows):
            seen.append(key)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.append(key)
    return seen


def write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    fieldnames = preferred_field_order(rows)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=json_default) + '\n')


def format_markdown_table(rows: list[dict[str, Scalar]], columns: list[str]) -> list[str]:
    if not rows:
        return ['_No rows._']
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join(['---'] * len(columns)) + ' |',
    ]
    for row in rows:
        pieces: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                pieces.append(f'{value:.6f}')
            else:
                pieces.append(str(value))
        lines.append('| ' + ' | '.join(pieces) + ' |')
    return lines


def build_output_paths(run_dir: Path) -> OutputPaths:
    data_dir = run_dir / 'data'
    return OutputPaths(
        run_dir=run_dir,
        data_dir=data_dir,
        benchmark_plan_json=data_dir / 'benchmark-plan.json',
        planned_conditions_csv=data_dir / 'planned-conditions.csv',
        trials_csv=data_dir / 'trials.csv',
        condition_summary_csv=data_dir / 'condition-summary.csv',
        family_scale_leaderboard_csv=data_dir / 'family-scale-leaderboard.csv',
        run_metadata_json=data_dir / 'run-metadata.json',
        benchmark_report_md=run_dir / 'benchmark-report.md',
        progress_json=data_dir / 'progress.json',
    )


def build_plan_payload(conditions: list[BenchmarkCondition], *, started_at: str, output_paths: OutputPaths) -> dict[str, Any]:
    repo_metadata = gather_repo_metadata(REPO_ROOT)
    algorithm_defaults = asdict(DEFAULT_EXPERIMENT.algorithm)
    signal_defaults = asdict(DEFAULT_EXPERIMENT.signal)

    conditions_payload = [condition_metadata_row(condition) for condition in conditions]
    estimated_total_seconds = float(sum(condition.estimated_condition_seconds for condition in conditions))
    group_trial_counts: dict[str, int] = defaultdict(int)
    group_condition_counts: dict[str, int] = defaultdict(int)
    for condition in conditions:
        group_trial_counts[condition.benchmark_group] += condition.scale.trial_count
        group_condition_counts[condition.benchmark_group] += 1

    return {
        'started_at_utc': started_at,
        'repo_root': str(REPO_ROOT),
        'output_run_dir': str(output_paths.run_dir),
        'benchmark_notes': [
            'Algorithmic parameters are locked to run_fischer2025_compact_signal_experiment.DEFAULT_EXPERIMENT.algorithm.',
            'In the current code, DEFAULT_EXPERIMENT.algorithm.count_sketch_depth is a multiplier and actual Count-Sketch depth is ceil(multiplier * log2(n)).',
            'Compact families use the compact-fast tier and unit-L2 normalization.',
            'Only signal-family parameters vary across compact conditions.',
            'The dense Gaussian reference is capped at n=10^5 because the current dense measurement path is linear in n.',
            'The n=10^12 and k=10^5 cases are intentionally sparse in repetition count so the full benchmark should remain below the eight-hour wall-clock target.',
        ],
        'runtime_estimation_model': 'estimated_trial_seconds = 2e-5 * (measurement_count + signature_length * expected_signal_nnz) for compact tiers, with a denser linear-in-n surrogate for the dense Gaussian reference tier',
        'target_runtime_hours': TARGET_RUNTIME_HOURS,
        'estimated_total_seconds': estimated_total_seconds,
        'estimated_total_hours': estimated_total_seconds / 3600.0,
        'estimated_within_target': bool(estimated_total_seconds <= TARGET_RUNTIME_HOURS * 3600.0),
        'condition_count': len(conditions),
        'planned_trial_count': sum(condition.scale.trial_count for condition in conditions),
        'group_condition_counts': dict(group_condition_counts),
        'group_trial_counts': dict(group_trial_counts),
        'parameter_source_file': str(PARAMETER_SOURCE),
        'parameter_source_sha256': sha256_of_path(PARAMETER_SOURCE),
        'benchmark_script_file': str(Path(__file__).resolve()),
        'benchmark_script_sha256': sha256_of_path(Path(__file__).resolve()),
        'fixed_algorithm_defaults': algorithm_defaults,
        'count_sketch_depth_semantics': 'DEFAULT_EXPERIMENT.algorithm.count_sketch_depth is a multiplier; actual Count-Sketch depth is ceil(multiplier * log2(n)).',
        'signal_default_snapshot': signal_defaults,
        'problem_default_snapshot': asdict(DEFAULT_EXPERIMENT.problem),
        'execution_default_snapshot': asdict(DEFAULT_EXPERIMENT.execution),
        'compact_runtime_contract': compact_fast_runtime_contract(),
        'repo_metadata': repo_metadata,
        'python_version': sys.version,
        'platform': platform.platform(),
        'numpy_version': np.__version__,
        'conditions': conditions_payload,
    }


def build_run_metadata(
    *,
    started_at: str,
    finished_at: str,
    elapsed_seconds: float,
    estimated_total_seconds: float,
    condition_summaries: list[Row],
) -> dict[str, Any]:
    repo_metadata = gather_repo_metadata(REPO_ROOT)
    return {
        'started_at_utc': started_at,
        'finished_at_utc': finished_at,
        'elapsed_seconds': elapsed_seconds,
        'elapsed_hours': elapsed_seconds / 3600.0,
        'estimated_total_seconds': estimated_total_seconds,
        'estimated_total_hours': estimated_total_seconds / 3600.0,
        'estimate_ratio_actual_over_estimated': elapsed_seconds / estimated_total_seconds if estimated_total_seconds > 0 else float('nan'),
        'completed_condition_count': len(condition_summaries),
        'repo_metadata': repo_metadata,
        'python_version': sys.version,
        'platform': platform.platform(),
        'numpy_version': np.__version__,
    }


def build_report_markdown(
    *,
    plan_payload: dict[str, Any],
    condition_summaries: list[Row],
    family_scale_leaderboard: list[Row],
    run_metadata: dict[str, Any],
    output_paths: OutputPaths,
) -> str:
    by_group: dict[str, int] = defaultdict(int)
    for row in condition_summaries:
        by_group[str(row['benchmark_group'])] += int(row['trial_count'])

    lines = [
        '# Fischer2025 Fixed-Parameter Large-Scale Benchmark',
        '',
        '## Scope',
        '',
        '- Algorithmic parameters were locked to `run_fischer2025_compact_signal_experiment.py`.',
        '- Compact families were run in the strict `compact-fast` tier.',
        '- A dense Gaussian reference family was included in the dense reference tier at `n=10^5`, `k=1000`.',
        '- This run directory is intended to support later technical-report tables and appendices.',
        '',
        '## Runtime',
        '',
        f"- Estimated total runtime: `{plan_payload['estimated_total_hours']:.2f}` hours.",
        f"- Actual total runtime: `{run_metadata['elapsed_hours']:.2f}` hours.",
        f"- Completed conditions: `{run_metadata['completed_condition_count']}`.",
        '',
        '## Locked Algorithm Parameters',
        '',
    ]

    algorithm_defaults = plan_payload['fixed_algorithm_defaults']
    algorithm_rows = [{'parameter': key, 'value': value} for key, value in algorithm_defaults.items()]
    lines.extend(format_markdown_table(algorithm_rows, ['parameter', 'value']))
    lines.extend(
        [
            '',
            '## Trial Counts By Group',
            '',
        ]
    )
    group_rows = [{'benchmark_group': key, 'trial_count': value} for key, value in sorted(by_group.items())]
    lines.extend(format_markdown_table(group_rows, ['benchmark_group', 'trial_count']))
    lines.extend(
        [
            '',
            '## Best Profile Per Family/Scale',
            '',
        ]
    )
    lines.extend(
        format_markdown_table(
            family_scale_leaderboard,
            ['benchmark_group', 'family_label', 'scale_id', 'best_profile_name', 'success_rate', 'r_p90', 'total_time_seconds_mean'],
        )
    )
    lines.extend(
        [
            '',
            '## Data Files',
            '',
            f'- Planned conditions: `{output_paths.planned_conditions_csv.relative_to(output_paths.run_dir)}`',
            f'- Trial-level rows: `{output_paths.trials_csv.relative_to(output_paths.run_dir)}`',
            f'- Condition summaries: `{output_paths.condition_summary_csv.relative_to(output_paths.run_dir)}`',
            f'- Family/scale leaderboard: `{output_paths.family_scale_leaderboard_csv.relative_to(output_paths.run_dir)}`',
            f'- Plan JSON: `{output_paths.benchmark_plan_json.relative_to(output_paths.run_dir)}`',
            f'- Run metadata: `{output_paths.run_metadata_json.relative_to(output_paths.run_dir)}`',
            '',
            '## Notes',
            '',
            '- The dense Gaussian family is deliberately limited to `n=10^5` because the current dense measurement path loops over all nonzero coordinates.',
            '- The `compact-max` and `compact-ultra-k` groups use only one representative profile per selected family to keep the complete benchmark inside the target wall-clock budget.',
        ]
    )
    return '\n'.join(lines) + '\n'


def write_progress(
    path: Path,
    *,
    completed_conditions: int,
    total_conditions: int,
    completed_trials: int,
    total_trials: int,
    elapsed_seconds: float,
) -> None:
    trial_fraction = completed_trials / max(1, total_trials)
    write_json(
        path,
        {
            'completed_conditions': completed_conditions,
            'total_conditions': total_conditions,
            'completed_trials': completed_trials,
            'total_trials': total_trials,
            'trial_fraction': trial_fraction,
            'trial_percent': 100.0 * trial_fraction,
            'elapsed_seconds': elapsed_seconds,
            'elapsed_hours': elapsed_seconds / 3600.0,
        },
    )


def render_progress_bar(completed: int, total: int, *, width: int = 32) -> str:
    total = max(1, total)
    clipped = min(max(completed, 0), total)
    filled = int(width * clipped / total)
    return '#' * filled + '-' * (width - filled)


def print_progress_bar(*, completed_trials: int, total_trials: int) -> None:
    fraction = completed_trials / max(1, total_trials)
    bar = render_progress_bar(completed_trials, total_trials)
    print(f'progress [{bar}] {completed_trials}/{total_trials} trials ({100.0 * fraction:5.1f}%)', flush=True)


def main() -> int:
    validate_algorithm_template()
    started_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    run_stamp = datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S')
    output_paths = build_output_paths(STUDY_ROOT / run_stamp)
    output_paths.data_dir.mkdir(parents=True, exist_ok=True)
    STUDY_ROOT.mkdir(parents=True, exist_ok=True)

    conditions = build_benchmark_conditions()
    plan_payload = build_plan_payload(conditions, started_at=started_at, output_paths=output_paths)
    write_json(output_paths.benchmark_plan_json, plan_payload)
    write_csv(output_paths.planned_conditions_csv, [condition_metadata_row(condition) for condition in conditions])
    (STUDY_ROOT / 'LATEST_RUN.txt').write_text(str(output_paths.run_dir.relative_to(STUDY_ROOT)) + '\n')

    total_conditions = len(conditions)
    total_trials = sum(condition.scale.trial_count for condition in conditions)
    estimated_total_seconds = float(plan_payload['estimated_total_seconds'])

    print(f'Output directory: {output_paths.run_dir}')
    print(f'Planned conditions: {total_conditions}')
    print(f'Planned trials: {total_trials}')
    print(f'Estimated runtime: {estimated_total_seconds / 3600.0:.2f} hours')
    print()

    benchmark_start = perf_counter()
    all_rows: list[Row] = []
    completed_trials = 0
    print_progress_bar(completed_trials=completed_trials, total_trials=total_trials)

    for condition_index, condition in enumerate(conditions, start=1):
        print(
            ' '.join(
                [
                    f'[{condition_index}/{total_conditions}]',
                    f'group={condition.benchmark_group}',
                    f'family={condition.signal_family}',
                    f'profile={condition.profile_name}',
                    f'scale={condition.scale.scale_id}',
                    f'trials={condition.scale.trial_count}',
                    f'est≈{condition.estimated_condition_seconds / 60.0:.1f}m',
                ]
            )
        )
        condition_rows = run_condition(condition, condition_index=condition_index)
        all_rows.extend(condition_rows)
        completed_trials += len(condition_rows)
        elapsed_seconds = perf_counter() - benchmark_start
        write_csv(output_paths.trials_csv, all_rows)
        write_progress(
            output_paths.progress_json,
            completed_conditions=condition_index,
            total_conditions=total_conditions,
            completed_trials=completed_trials,
            total_trials=total_trials,
            elapsed_seconds=elapsed_seconds,
        )
        print_progress_bar(completed_trials=completed_trials, total_trials=total_trials)

    elapsed_seconds = perf_counter() - benchmark_start
    condition_summaries = summarize_conditions(all_rows)
    family_scale_leaderboard = build_family_scale_leaderboard(condition_summaries)
    finished_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    run_metadata = build_run_metadata(
        started_at=started_at,
        finished_at=finished_at,
        elapsed_seconds=elapsed_seconds,
        estimated_total_seconds=estimated_total_seconds,
        condition_summaries=condition_summaries,
    )

    write_csv(output_paths.condition_summary_csv, condition_summaries)
    write_csv(output_paths.family_scale_leaderboard_csv, family_scale_leaderboard)
    write_json(output_paths.run_metadata_json, run_metadata)
    output_paths.benchmark_report_md.write_text(
        build_report_markdown(
            plan_payload=plan_payload,
            condition_summaries=condition_summaries,
            family_scale_leaderboard=family_scale_leaderboard,
            run_metadata=run_metadata,
            output_paths=output_paths,
        )
    )

    print()
    print(f'Finished. Actual runtime: {elapsed_seconds / 3600.0:.2f} hours')
    print(f'Trial rows: {len(all_rows)} -> {output_paths.trials_csv}')
    print(f'Condition summary: {output_paths.condition_summary_csv}')
    print(f'Benchmark report: {output_paths.benchmark_report_md}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
