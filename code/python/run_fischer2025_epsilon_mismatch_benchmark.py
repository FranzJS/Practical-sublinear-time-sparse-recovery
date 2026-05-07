#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Callable

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')
Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import generate_compressible_two_block_signal, generate_underestimated_k_signal
from fastcs.study import measurement_count, run_parameter_grid


# Warning: this epsilon-mismatch study still uses dense legacy signal generators.
# Keep it for reference comparisons, not as the fast-tier sparse benchmark path.


SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class BenchmarkFamily:
    key: str
    name: str
    metadata: dict[str, int | float | str]
    factory: SignalFactory


@dataclass(frozen=True)
class BenchmarkBlueprint:
    config_id: str
    profile_name: str
    alpha_bucket: float
    alpha_count_sketch: float
    schedule_count_sketch: float
    schedule_tail: float
    structured_redundancy_factor: float
    structured_min_symbol_errors: int
    theta_accept: float
    alpha_sample: float
    decode_max_distance_fraction: float


PROFILE_OVERRIDES = [
    {
        'profile_name': 'strict-threshold',
        'theta_accept': 3.0,
        'alpha_sample': 4.0,
        'decode_max_distance_fraction': 0.10,
    },
    {
        'profile_name': 'balanced-threshold',
        'theta_accept': 1.5,
        'alpha_sample': 8.0,
        'decode_max_distance_fraction': 0.15,
    },
]


class ProgressTracker:
    def __init__(self, total_batches: int, *, enabled: bool) -> None:
        self.total_batches = max(1, total_batches)
        self.enabled = enabled
        self.completed = 0
        self.last_percent = -1

    def tick(self, *, family_key: str, stage: str, epsilon: float, config_id: str) -> None:
        self.completed += 1
        if not self.enabled:
            return
        percent = int((100 * self.completed) / self.total_batches)
        if percent > self.last_percent:
            self.last_percent = percent
            print(
                f'[{percent:3d}%] family={family_key} stage={stage} epsilon={epsilon:g} config={config_id}',
                file=sys.stderr,
                flush=True,
            )


def parse_int_csv(text: str) -> list[int]:
    return [int(piece.strip()) for piece in text.split(',') if piece.strip()]


def parse_float_csv(text: str) -> list[float]:
    return [float(piece.strip()) for piece in text.split(',') if piece.strip()]


def parse_text_csv(text: str) -> list[str]:
    return [piece.strip() for piece in text.split(',') if piece.strip()]


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    return float(np.quantile(np.asarray(values, dtype=float), q))


def slug_float(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace('.', 'p')


def scheduled_depth(multiplier: float, n: int) -> int:
    return max(1, int(np.ceil(multiplier * np.log2(max(n, 2)))))


def scheduled_tail_repetitions(multiplier: float, n: int) -> int:
    return max(1, int(np.ceil(multiplier * np.log2(max(n, 2)))))


def c_epsilon_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / ((params.k / params.epsilon) * np.log2(max(params.n, 2))))


def config_identifier(blueprint: BenchmarkBlueprint) -> str:
    return '-'.join(
        [
            blueprint.profile_name,
            f'ab{slug_float(blueprint.alpha_bucket)}',
            f'acs{slug_float(blueprint.alpha_count_sketch)}',
            f'cr{slug_float(blueprint.schedule_count_sketch)}',
            f'ct{slug_float(blueprint.schedule_tail)}',
            f'red{slug_float(blueprint.structured_redundancy_factor)}',
            f'sym{blueprint.structured_min_symbol_errors}',
            f'theta{slug_float(blueprint.theta_accept)}',
            f'sample{slug_float(blueprint.alpha_sample)}',
            f'decode{slug_float(blueprint.decode_max_distance_fraction)}',
        ]
    )


def build_compressible_family(args: argparse.Namespace) -> BenchmarkFamily:
    return BenchmarkFamily(
        key='compressible',
        name='compressible-two-block',
        metadata={
            'family_group': 'compressible',
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'shoulder_decay': args.shoulder_decay,
            'noise_fraction': args.noise_fraction,
        },
        factory=lambda params, rng: generate_compressible_two_block_signal(
            params.n,
            params.k,
            rng,
            head_amplitude=args.head_amplitude,
            shoulder_ratio=args.shoulder_ratio,
            shoulder_decay=args.shoulder_decay,
            noise_fraction=args.noise_fraction,
        ),
    )


def build_underestimated_family(args: argparse.Namespace) -> BenchmarkFamily:
    return BenchmarkFamily(
        key='underestimated-k',
        name='underestimated-k-extended-shoulder',
        metadata={
            'family_group': 'underestimated-k',
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'shoulder_end_ratio': args.underestimated_shoulder_end_ratio,
            'noise_fraction': args.noise_fraction,
            'total_support_factor': args.underestimated_total_support_factor,
        },
        factory=lambda params, rng: generate_underestimated_k_signal(
            params.n,
            params.k,
            rng,
            total_support_factor=args.underestimated_total_support_factor,
            head_amplitude=args.head_amplitude,
            shoulder_ratio=args.shoulder_ratio,
            shoulder_end_ratio=args.underestimated_shoulder_end_ratio,
            noise_fraction=args.noise_fraction,
        ),
    )


def build_family_map(args: argparse.Namespace) -> dict[str, BenchmarkFamily]:
    families = {
        'compressible': build_compressible_family(args),
        'underestimated-k': build_underestimated_family(args),
    }
    requested = parse_text_csv(args.families)
    return {key: families[key] for key in requested}


def build_params(
    *,
    n: int,
    k: int,
    epsilon: float,
    blueprint: BenchmarkBlueprint,
) -> Fischer2025Parameters:
    return Fischer2025Parameters(
        n=n,
        k=k,
        epsilon=epsilon,
        d_hash=3,
        coding_scheme='structured-balanced',
        alpha_bucket=blueprint.alpha_bucket,
        alpha_signature=1.0,
        structured_redundancy_factor=blueprint.structured_redundancy_factor,
        structured_min_symbol_errors=blueprint.structured_min_symbol_errors,
        structured_min_inner_distance=4,
        alpha_count_sketch=blueprint.alpha_count_sketch,
        count_sketch_depth=scheduled_depth(blueprint.schedule_count_sketch, n),
        theta_accept=blueprint.theta_accept,
        beta_output=3.0,
        alpha_sample=blueprint.alpha_sample,
        c0=128,
        tail_repetitions=scheduled_tail_repetitions(blueprint.schedule_tail, n),
        decode_max_distance_fraction=blueprint.decode_max_distance_fraction,
        compute_code_distance_diagnostics=False,
    )


def stage_sort_key(blueprint: BenchmarkBlueprint) -> tuple[float, str]:
    params = build_params(n=2048, k=40, epsilon=1.0, blueprint=blueprint)
    return (measurement_count(params), blueprint.config_id)


def build_stage_a_blueprints(args: argparse.Namespace) -> list[BenchmarkBlueprint]:
    blueprints: list[BenchmarkBlueprint] = []
    profile = next(profile for profile in PROFILE_OVERRIDES if str(profile['profile_name']) == 'strict-threshold')
    for alpha_count_sketch in parse_float_csv(args.stage_a_alpha_count_sketches):
        for c_r in parse_float_csv(args.stage_a_c_rs):
            for c_tail in parse_float_csv(args.stage_a_c_tails):
                for redundancy_factor in parse_float_csv(args.redundancy_factors):
                    for min_symbol_errors in parse_int_csv(args.min_symbol_errors):
                        blueprint = BenchmarkBlueprint(
                            config_id='',
                            profile_name=str(profile['profile_name']),
                            alpha_bucket=args.stage_a_alpha_bucket,
                            alpha_count_sketch=alpha_count_sketch,
                            schedule_count_sketch=c_r,
                            schedule_tail=c_tail,
                            structured_redundancy_factor=redundancy_factor,
                            structured_min_symbol_errors=min_symbol_errors,
                            theta_accept=float(profile['theta_accept']),
                            alpha_sample=float(profile['alpha_sample']),
                            decode_max_distance_fraction=float(profile['decode_max_distance_fraction']),
                        )
                        blueprints.append(blueprint.__class__(**(blueprint.__dict__ | {'config_id': config_identifier(blueprint)})))
    blueprints.sort(key=stage_sort_key)
    return blueprints


def build_stage_b_blueprints(args: argparse.Namespace, selected_code_rows: list[dict[str, float | int | str]]) -> list[BenchmarkBlueprint]:
    blueprints: list[BenchmarkBlueprint] = []
    seen: set[str] = set()
    for selected in selected_code_rows:
        redundancy_factor = float(selected['structured_redundancy_factor'])
        min_symbol_errors = int(selected['structured_min_symbol_errors'])
        for profile in PROFILE_OVERRIDES:
            for alpha_bucket in parse_float_csv(args.alpha_buckets):
                for alpha_count_sketch in parse_float_csv(args.alpha_count_sketches):
                    for c_r in parse_float_csv(args.c_rs):
                        for c_tail in parse_float_csv(args.c_tails):
                            blueprint = BenchmarkBlueprint(
                                config_id='',
                                profile_name=str(profile['profile_name']),
                                alpha_bucket=alpha_bucket,
                                alpha_count_sketch=alpha_count_sketch,
                                schedule_count_sketch=c_r,
                                schedule_tail=c_tail,
                                structured_redundancy_factor=redundancy_factor,
                                structured_min_symbol_errors=min_symbol_errors,
                                theta_accept=float(profile['theta_accept']),
                                alpha_sample=float(profile['alpha_sample']),
                                decode_max_distance_fraction=float(profile['decode_max_distance_fraction']),
                            )
                            config_id = config_identifier(blueprint)
                            if config_id in seen:
                                continue
                            seen.add(config_id)
                            blueprints.append(blueprint.__class__(**(blueprint.__dict__ | {'config_id': config_id})))
    blueprints.sort(key=stage_sort_key)
    return blueprints


def lift_blueprint(summary: dict[str, float | int | str]) -> BenchmarkBlueprint:
    return BenchmarkBlueprint(
        config_id=str(summary['config_id']),
        profile_name=str(summary['benchmark_profile']),
        alpha_bucket=float(summary['alpha_bucket']),
        alpha_count_sketch=float(summary['alpha_count_sketch']),
        schedule_count_sketch=float(summary['schedule_count_sketch']),
        schedule_tail=float(summary['schedule_tail']),
        structured_redundancy_factor=float(summary['structured_redundancy_factor']),
        structured_min_symbol_errors=int(summary['structured_min_symbol_errors']),
        theta_accept=float(summary['theta_accept']),
        alpha_sample=float(summary['alpha_sample']),
        decode_max_distance_fraction=float(summary['decode_max_distance_fraction']),
    )


def run_blueprints(
    *,
    blueprints: list[BenchmarkBlueprint],
    family: BenchmarkFamily,
    epsilons: list[float],
    signal_seeds: list[int],
    sketch_seeds: list[int],
    n: int,
    k: int,
    stage: str,
    progress: ProgressTracker,
) -> list[dict[str, float | int | bool | str]]:
    rows: list[dict[str, float | int | bool | str]] = []
    for blueprint_index, blueprint in enumerate(blueprints):
        for epsilon_index, epsilon in enumerate(epsilons):
            params = build_params(n=n, k=k, epsilon=epsilon, blueprint=blueprint)
            for sketch_seed in sketch_seeds:
                batch_rows = run_parameter_grid(
                    [params],
                    family.factory,
                    signal_seeds,
                    base_plan_seed=sketch_seed * 1_000_000 + blueprint_index * 10_000 + epsilon_index * 1_000,
                    include_timing=True,
                )
                success_target = 1.0 + epsilon
                constant = c_epsilon_constant(params)
                for row in batch_rows:
                    ratio = float(row['normalized_l2_over_tail'])
                    row['config_id'] = blueprint.config_id
                    row['stage'] = stage
                    row['benchmark_profile'] = blueprint.profile_name
                    row['schedule_count_sketch'] = blueprint.schedule_count_sketch
                    row['schedule_tail'] = blueprint.schedule_tail
                    row['structured_redundancy_factor'] = blueprint.structured_redundancy_factor
                    row['structured_min_symbol_errors'] = blueprint.structured_min_symbol_errors
                    row['signature_length'] = params.signature_length
                    row['c_epsilon_constant'] = constant
                    row['success_target'] = bool(ratio <= success_target)
                    row['success_target_threshold'] = success_target
                    row['scaled_excess'] = float((ratio - 1.0) / epsilon)
                    for key, value in family.metadata.items():
                        row[key] = value
                    row['family_key'] = family.key
                    row['family_name'] = family.name
                    rows.append(row)
                progress.tick(family_key=family.key, stage=stage, epsilon=epsilon, config_id=blueprint.config_id)
    return rows


def mean_value(rows: list[dict[str, float | int | bool | str]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def summarize_rows(rows: list[dict[str, float | int | bool | str]]) -> list[dict[str, float | int | str]]:
    rows_by_key: dict[tuple[str, float], list[dict[str, float | int | bool | str]]] = defaultdict(list)
    for row in rows:
        rows_by_key[(str(row['config_id']), float(row['epsilon']))].append(row)

    summaries: list[dict[str, float | int | str]] = []
    for (config_id, epsilon), config_rows in rows_by_key.items():
        row0 = config_rows[0]
        ratios = [float(row['normalized_l2_over_tail']) for row in config_rows]
        scaled_excesses = [float(row['scaled_excess']) for row in config_rows]
        summaries.append(
            {
                'config_id': config_id,
                'stage': str(row0['stage']),
                'family_key': str(row0['family_key']),
                'family_name': str(row0['family_name']),
                'benchmark_profile': str(row0['benchmark_profile']),
                'n': int(row0['n']),
                'k': int(row0['k']),
                'epsilon': epsilon,
                'alpha_bucket': float(row0['alpha_bucket']),
                'alpha_count_sketch': float(row0['alpha_count_sketch']),
                'count_sketch_depth': int(row0['count_sketch_depth']),
                'theta_accept': float(row0['theta_accept']),
                'alpha_sample': float(row0['alpha_sample']),
                'tail_repetitions': int(row0['tail_repetitions']),
                'decode_max_distance_fraction': float(row0['decode_max_distance_fraction']),
                'schedule_count_sketch': float(row0['schedule_count_sketch']),
                'schedule_tail': float(row0['schedule_tail']),
                'structured_redundancy_factor': float(row0['structured_redundancy_factor']),
                'structured_min_symbol_errors': int(row0['structured_min_symbol_errors']),
                'signature_length': int(row0['signature_length']),
                'measurement_count': int(row0['measurement_count']),
                'bucket_measurements': int(row0['bucket_measurements']),
                'count_sketch_measurements': int(row0['count_sketch_measurements']),
                'tail_measurements': int(row0['tail_measurements']),
                'c_epsilon_constant': float(row0['c_epsilon_constant']),
                'trial_count': len(config_rows),
                'success_rate': mean_value(config_rows, 'success_target'),
                'r_mean': float(mean(ratios)),
                'r_median': float(median(ratios)),
                'r_p90': quantile(ratios, 0.9),
                'r_p95': quantile(ratios, 0.95),
                'scaled_excess_mean': float(mean(scaled_excesses)),
                'scaled_excess_median': float(median(scaled_excesses)),
                'scaled_excess_p90': quantile(scaled_excesses, 0.9),
                'scaled_excess_p95': quantile(scaled_excesses, 0.95),
                'support_recall_mean': mean_value(config_rows, 'support_recall'),
                'candidate_fraction_mean': mean_value(config_rows, 'candidate_fraction'),
                'query_fraction_mean': mean_value(config_rows, 'query_fraction'),
                'decoder_work_mean': mean_value(config_rows, 'decoder_work'),
                'recover_time_seconds_mean': mean_value(config_rows, 'recover_time_seconds'),
                'total_time_seconds_mean': mean_value(config_rows, 'total_time_seconds'),
            }
        )
    summaries.sort(key=lambda row: (str(row['config_id']), float(row['epsilon'])))
    return summaries


def aggregate_over_epsilons(summaries: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    grouped: dict[str, list[dict[str, float | int | str]]] = defaultdict(list)
    for summary in summaries:
        grouped[str(summary['config_id'])].append(summary)

    aggregate_rows: list[dict[str, float | int | str]] = []
    for config_id, config_summaries in grouped.items():
        config_summaries.sort(key=lambda row: float(row['epsilon']))
        row0 = config_summaries[0]
        aggregate_rows.append(
            {
                'config_id': config_id,
                'stage': str(row0['stage']),
                'family_key': str(row0['family_key']),
                'family_name': str(row0['family_name']),
                'benchmark_profile': str(row0['benchmark_profile']),
                'n': int(row0['n']),
                'k': int(row0['k']),
                'alpha_bucket': float(row0['alpha_bucket']),
                'alpha_count_sketch': float(row0['alpha_count_sketch']),
                'theta_accept': float(row0['theta_accept']),
                'alpha_sample': float(row0['alpha_sample']),
                'schedule_count_sketch': float(row0['schedule_count_sketch']),
                'schedule_tail': float(row0['schedule_tail']),
                'structured_redundancy_factor': float(row0['structured_redundancy_factor']),
                'structured_min_symbol_errors': int(row0['structured_min_symbol_errors']),
                'decode_max_distance_fraction': float(row0['decode_max_distance_fraction']),
                'epsilon_count': len(config_summaries),
                'success_rate_min': min(float(row['success_rate']) for row in config_summaries),
                'success_rate_mean': float(mean(float(row['success_rate']) for row in config_summaries)),
                'r_p90_worst': max(float(row['r_p90']) for row in config_summaries),
                'r_median_worst': max(float(row['r_median']) for row in config_summaries),
                'scaled_excess_p90_worst': max(float(row['scaled_excess_p90']) for row in config_summaries),
                'scaled_excess_median_worst': max(float(row['scaled_excess_median']) for row in config_summaries),
                'c_epsilon_constant_max': max(float(row['c_epsilon_constant']) for row in config_summaries),
                'c_epsilon_constant_mean': float(mean(float(row['c_epsilon_constant']) for row in config_summaries)),
                'epsilon_values': ','.join(f"{float(row['epsilon']):g}" for row in config_summaries),
            }
        )
    aggregate_rows.sort(
        key=lambda row: (
            float(row['c_epsilon_constant_max']),
            float(row['scaled_excess_p90_worst']),
            float(row['r_p90_worst']),
            str(row['config_id']),
        )
    )
    return aggregate_rows


def select_top_aggregate(
    rows: list[dict[str, float | int | str]],
    *,
    top_n: int,
    success_threshold: float,
) -> list[dict[str, float | int | str]]:
    feasible = [row for row in rows if float(row['success_rate_min']) >= success_threshold]
    pool = feasible if feasible else rows
    ordered = sorted(
        pool,
        key=lambda row: (
            float(row['c_epsilon_constant_max']),
            float(row['scaled_excess_p90_worst']),
            float(row['r_p90_worst']),
            str(row['config_id']),
        ),
    )
    return ordered[:top_n]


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


def plot_success_vs_constant(summaries: list[dict[str, float | int | str]], path: Path, title: str) -> None:
    colors = {1.0: '#005f73', 0.1: '#bb3e03', 0.01: '#ee9b00'}
    markers = {'strict-threshold': 'o', 'balanced-threshold': '^'}
    plt.figure(figsize=(8.4, 5.4))
    seen_labels: set[str] = set()
    for summary in summaries:
        epsilon = float(summary['epsilon'])
        profile = str(summary['benchmark_profile'])
        label = f'eps={epsilon:g}, {profile}'
        plt.scatter(
            [float(summary['c_epsilon_constant'])],
            [float(summary['success_rate'])],
            c=colors.get(epsilon, '#666666'),
            marker=markers.get(profile, 'o'),
            s=42,
            alpha=0.8,
            label=label if label not in seen_labels else None,
        )
        seen_labels.add(label)
    plt.xlabel('Measured constant C_epsilon = m / ((k / epsilon) log2 n)')
    plt.ylabel('Empirical success rate for R <= 1 + epsilon')
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def total_batches(
    family_count: int,
    epsilons: list[float],
    sketch_seeds_search: list[int],
    sketch_seeds_refine: list[int],
    sketch_seeds_large: list[int],
    stage_a_count: int,
    stage_b_count_estimate: int,
    refine_top: int,
    large_k_count: int,
) -> int:
    per_family = (
        stage_a_count * len(epsilons) * len(sketch_seeds_search)
        + stage_b_count_estimate * len(epsilons) * len(sketch_seeds_search)
        + refine_top * len(epsilons) * len(sketch_seeds_refine)
        + refine_top * len(epsilons) * len(sketch_seeds_large) * large_k_count
    )
    return family_count * per_family


def main() -> int:
    parser = argparse.ArgumentParser(description='Run the Fischer2025 structured-balanced benchmark across epsilon and underestimated-k stress families.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--families', default='compressible,underestimated-k')
    parser.add_argument('--search-n', type=int, default=2048)
    parser.add_argument('--search-k', type=int, default=40)
    parser.add_argument('--refine-n', type=int, default=8192)
    parser.add_argument('--refine-k', type=int, default=40)
    parser.add_argument('--large-n', type=int, default=100000)
    parser.add_argument('--large-ks', default='40,100,1000')
    parser.add_argument('--epsilons', default='1,0.1,0.01')
    parser.add_argument('--signal-seeds-search', default='1,2,3,4')
    parser.add_argument('--sketch-seeds-search', default='101,102')
    parser.add_argument('--signal-seeds-refine', default='11,12,13,14,15,16')
    parser.add_argument('--sketch-seeds-refine', default='201,202')
    parser.add_argument('--signal-seeds-large', default='31,32,33,34,35,36')
    parser.add_argument('--sketch-seeds-large', default='301,302')
    parser.add_argument('--success-threshold', type=float, default=0.75)
    parser.add_argument('--stage-a-alpha-bucket', type=float, default=2.0)
    parser.add_argument('--stage-a-alpha-count-sketches', default='1.5')
    parser.add_argument('--stage-a-c-rs', default='0.35,0.55')
    parser.add_argument('--stage-a-c-tails', default='0.2,0.35')
    parser.add_argument('--redundancy-factors', default='1.25,1.4,1.8,2.25')
    parser.add_argument('--min-symbol-errors', default='1,2')
    parser.add_argument('--stage-a-top', type=int, default=2)
    parser.add_argument('--alpha-buckets', default='1.75,2.0,2.25')
    parser.add_argument('--alpha-count-sketches', default='1.5,2.0')
    parser.add_argument('--c-rs', default='0.35,0.55,0.75')
    parser.add_argument('--c-tails', default='0.2,0.35,0.55')
    parser.add_argument('--stage-b-top', type=int, default=6)
    parser.add_argument('--refine-top', type=int, default=3)
    parser.add_argument('--head-amplitude', type=float, default=1.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--noise-fraction', type=float, default=0.15)
    parser.add_argument('--underestimated-total-support-factor', type=int, default=10)
    parser.add_argument('--underestimated-shoulder-end-ratio', type=float, default=0.25)
    parser.add_argument('--show-progress', action='store_true')
    args = parser.parse_args()

    output_dir = args.output_dir
    data_dir = output_dir / 'data'
    figures_dir = output_dir / 'figures'
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    epsilons = parse_float_csv(args.epsilons)
    families = build_family_map(args)
    large_ks = parse_int_csv(args.large_ks)
    stage_a_blueprints = build_stage_a_blueprints(args)
    stage_b_count_estimate = len(build_stage_b_blueprints(args, [
        {
            'structured_redundancy_factor': stage_a_blueprints[0].structured_redundancy_factor,
            'structured_min_symbol_errors': stage_a_blueprints[0].structured_min_symbol_errors,
        },
        {
            'structured_redundancy_factor': stage_a_blueprints[min(1, len(stage_a_blueprints) - 1)].structured_redundancy_factor,
            'structured_min_symbol_errors': stage_a_blueprints[min(1, len(stage_a_blueprints) - 1)].structured_min_symbol_errors,
        },
    ]))
    progress = ProgressTracker(
        total_batches(
            len(families),
            epsilons,
            parse_int_csv(args.sketch_seeds_search),
            parse_int_csv(args.sketch_seeds_refine),
            parse_int_csv(args.sketch_seeds_large),
            len(stage_a_blueprints),
            stage_b_count_estimate,
            args.refine_top,
            len(large_ks),
        ),
        enabled=args.show_progress,
    )

    payload: dict[str, object] = {
        'epsilons': epsilons,
        'families': {},
        'args': {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
    }

    for family_key, family in families.items():
        family_data_dir = data_dir / family_key
        family_figures_dir = figures_dir / family_key
        family_data_dir.mkdir(parents=True, exist_ok=True)
        family_figures_dir.mkdir(parents=True, exist_ok=True)

        stage_a_rows = run_blueprints(
            blueprints=stage_a_blueprints,
            family=family,
            epsilons=epsilons,
            signal_seeds=parse_int_csv(args.signal_seeds_search),
            sketch_seeds=parse_int_csv(args.sketch_seeds_search),
            n=args.search_n,
            k=args.search_k,
            stage='stage-a-code-calibration',
            progress=progress,
        )
        stage_a_summary = summarize_rows(stage_a_rows)
        stage_a_aggregate = aggregate_over_epsilons(stage_a_summary)
        stage_a_selected = select_top_aggregate(stage_a_aggregate, top_n=args.stage_a_top, success_threshold=args.success_threshold)

        stage_b_blueprints = build_stage_b_blueprints(args, stage_a_selected)
        stage_b_rows = run_blueprints(
            blueprints=stage_b_blueprints,
            family=family,
            epsilons=epsilons,
            signal_seeds=parse_int_csv(args.signal_seeds_search),
            sketch_seeds=parse_int_csv(args.sketch_seeds_search),
            n=args.search_n,
            k=args.search_k,
            stage='stage-b-search',
            progress=progress,
        )
        stage_b_summary = summarize_rows(stage_b_rows)
        stage_b_aggregate = aggregate_over_epsilons(stage_b_summary)
        stage_b_selected = select_top_aggregate(stage_b_aggregate, top_n=args.stage_b_top, success_threshold=args.success_threshold)

        refine_blueprints = [lift_blueprint(summary) for summary in stage_b_selected]
        refine_rows = run_blueprints(
            blueprints=refine_blueprints,
            family=family,
            epsilons=epsilons,
            signal_seeds=parse_int_csv(args.signal_seeds_refine),
            sketch_seeds=parse_int_csv(args.sketch_seeds_refine),
            n=args.refine_n,
            k=args.refine_k,
            stage='stage-c-refine',
            progress=progress,
        )
        refine_summary = summarize_rows(refine_rows)
        refine_aggregate = aggregate_over_epsilons(refine_summary)
        refine_selected = select_top_aggregate(refine_aggregate, top_n=args.refine_top, success_threshold=args.success_threshold)

        large_summaries_by_k: dict[str, list[dict[str, float | int | str]]] = {}
        large_aggregate_by_k: dict[str, list[dict[str, float | int | str]]] = {}
        large_rows_all: list[dict[str, float | int | bool | str]] = []
        large_blueprints = [lift_blueprint(summary) for summary in refine_selected]
        for k in large_ks:
            large_rows = run_blueprints(
                blueprints=large_blueprints,
                family=family,
                epsilons=epsilons,
                signal_seeds=parse_int_csv(args.signal_seeds_large),
                sketch_seeds=parse_int_csv(args.sketch_seeds_large),
                n=args.large_n,
                k=k,
                stage=f'large-k-{k}',
                progress=progress,
            )
            large_rows_all.extend(large_rows)
            large_summary = summarize_rows(large_rows)
            large_summaries_by_k[str(k)] = large_summary
            large_aggregate_by_k[str(k)] = aggregate_over_epsilons(large_summary)

        write_csv(family_data_dir / 'stage-a-trials.csv', stage_a_rows)
        write_csv(family_data_dir / 'stage-a-summary.csv', stage_a_summary)
        write_csv(family_data_dir / 'stage-a-aggregate.csv', stage_a_aggregate)
        write_csv(family_data_dir / 'stage-b-trials.csv', stage_b_rows)
        write_csv(family_data_dir / 'stage-b-summary.csv', stage_b_summary)
        write_csv(family_data_dir / 'stage-b-aggregate.csv', stage_b_aggregate)
        write_csv(family_data_dir / 'stage-c-trials.csv', refine_rows)
        write_csv(family_data_dir / 'stage-c-summary.csv', refine_summary)
        write_csv(family_data_dir / 'stage-c-aggregate.csv', refine_aggregate)
        for k in large_ks:
            k_str = str(k)
            write_csv(family_data_dir / f'large-k{k}-trials.csv', [row for row in large_rows_all if int(row['k']) == k])
            write_csv(family_data_dir / f'large-k{k}-summary.csv', large_summaries_by_k[k_str])
            write_csv(family_data_dir / f'large-k{k}-aggregate.csv', large_aggregate_by_k[k_str])

        plot_success_vs_constant(stage_a_summary, family_figures_dir / 'stage-a-success.png', f'{family_key}: Stage A at n={args.search_n}')
        plot_success_vs_constant(stage_b_summary, family_figures_dir / 'stage-b-success.png', f'{family_key}: Stage B at n={args.search_n}')
        plot_success_vs_constant(refine_summary, family_figures_dir / 'stage-c-success.png', f'{family_key}: Stage C at n={args.refine_n}')
        for k in large_ks:
            plot_success_vs_constant(
                large_summaries_by_k[str(k)],
                family_figures_dir / f'large-k{k}-success.png',
                f'{family_key}: large-n validation at n={args.large_n}, k={k}',
            )

        payload['families'][family_key] = {
            'family': family.metadata | {'name': family.name, 'key': family.key},
            'stage_a_selected': stage_a_selected,
            'stage_b_selected': stage_b_selected,
            'refine_selected': refine_selected,
            'large_aggregate_by_k': large_aggregate_by_k,
            'large_summaries_by_k': large_summaries_by_k,
        }

        print(f'family={family_key} stage-a configs={len(stage_a_blueprints)} selected={len(stage_a_selected)}')
        for row in stage_a_selected:
            print('  stage-a pick', row['config_id'], 'Ceps<=', f"{float(row['c_epsilon_constant_max']):.3f}", 'min_success=', f"{float(row['success_rate_min']):.3f}")
        print(f'family={family_key} stage-b configs={len(stage_b_blueprints)} selected={len(stage_b_selected)}')
        for row in stage_b_selected[:3]:
            print('  stage-b pick', row['config_id'], 'Ceps<=', f"{float(row['c_epsilon_constant_max']):.3f}", 'min_success=', f"{float(row['success_rate_min']):.3f}")
        print(f'family={family_key} refine configs={len(refine_blueprints)} selected={len(refine_selected)}')
        for row in refine_selected:
            print('  refine pick', row['config_id'], 'Ceps<=', f"{float(row['c_epsilon_constant_max']):.3f}", 'min_success=', f"{float(row['success_rate_min']):.3f}", 'worst_scaled_excess_p90=', f"{float(row['scaled_excess_p90_worst']):.3f}")
        for k in large_ks:
            best = large_aggregate_by_k[str(k)][0]
            print(
                '  large',
                f'k={k}',
                best['config_id'],
                'Ceps<=', f"{float(best['c_epsilon_constant_max']):.3f}",
                'min_success=', f"{float(best['success_rate_min']):.3f}",
                'worst_scaled_excess_p90=', f"{float(best['scaled_excess_p90_worst']):.3f}",
            )

    (data_dir / 'summary.json').write_text(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
