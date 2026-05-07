#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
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

from fastcs.coding import balanced_codeword_capacity
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import generate_compressible_two_block_signal
from fastcs.study import measurement_count, run_parameter_grid


# Warning: this script still runs the dense legacy benchmark path.
# It materializes dense signals and should not be used as evidence of fast-tier runtime.


@dataclass(frozen=True)
class BenchmarkFamily:
    name: str
    metadata: dict[str, int | float | str]
    factory: Callable[[Fischer2025Parameters, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class BenchmarkConfig:
    config_id: str
    benchmark_profile: str
    params: Fischer2025Parameters


PROFILE_OVERRIDES = [
    {
        'benchmark_profile': 'strict-threshold',
        'theta_accept': 3.0,
        'alpha_sample': 4.0,
        'tail_repetitions': 7,
        'decode_max_distance_fraction': 0.10,
    },
    {
        'benchmark_profile': 'balanced-threshold',
        'theta_accept': 1.5,
        'alpha_sample': 8.0,
        'tail_repetitions': 9,
        'decode_max_distance_fraction': 0.15,
    },
    {
        'benchmark_profile': 'permissive-threshold',
        'theta_accept': 0.75,
        'alpha_sample': 12.0,
        'tail_repetitions': 11,
        'decode_max_distance_fraction': 0.20,
    },
]

CORE_GRID = {
    'alpha_bucket': [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    'alpha_signature': [1.5, 2.0, 2.5, 3.0, 4.0],
    'alpha_count_sketch': [0.5, 1.0, 1.5, 2.0],
    'count_sketch_depth': [3, 5, 7],
}


def parse_int_csv(text: str) -> list[int]:
    return [int(piece.strip()) for piece in text.split(',') if piece.strip()]


def slug_float(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace('.', 'p')


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    array = np.asarray(values, dtype=float)
    return float(np.quantile(array, q))


def c_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / (params.k * np.log2(max(params.n, 2))))


def config_identifier(profile_name: str, params: Fischer2025Parameters) -> str:
    return '-'.join(
        [
            profile_name,
            f'ab{slug_float(params.alpha_bucket)}',
            f'asig{slug_float(params.alpha_signature)}',
            f'acs{slug_float(params.alpha_count_sketch)}',
            f'depth{params.count_sketch_depth}',
            f'theta{slug_float(params.theta_accept)}',
            f'sample{slug_float(params.alpha_sample)}',
            f'tail{params.tail_repetitions}',
            f'decode{slug_float(params.decode_max_distance_fraction)}',
        ]
    )


def build_benchmark_family(
    *,
    head_amplitude: float,
    shoulder_ratio: float,
    shoulder_decay: float,
    noise_fraction: float,
) -> BenchmarkFamily:
    return BenchmarkFamily(
        name='compressible-two-block',
        metadata={
            'family_group': 'compressible',
            'head_amplitude': head_amplitude,
            'shoulder_ratio': shoulder_ratio,
            'shoulder_decay': shoulder_decay,
            'noise_fraction': noise_fraction,
        },
        factory=lambda params, rng: generate_compressible_two_block_signal(
            params.n,
            params.k,
            rng,
            head_amplitude=head_amplitude,
            shoulder_ratio=shoulder_ratio,
            shoulder_decay=shoulder_decay,
            noise_fraction=noise_fraction,
        ),
    )


def build_configs(base_params: Fischer2025Parameters, *, core_limit: int | None, profile_limit: int | None) -> list[BenchmarkConfig]:
    configs: list[BenchmarkConfig] = []
    profiles = PROFILE_OVERRIDES if profile_limit is None else PROFILE_OVERRIDES[:profile_limit]
    core_values = list(product(*(CORE_GRID[name] for name in CORE_GRID)))
    if core_limit is not None:
        core_values = core_values[:core_limit]
    for profile in profiles:
        profile_name = str(profile['benchmark_profile'])
        overrides = {key: value for key, value in profile.items() if key != 'benchmark_profile'}
        for alpha_bucket, alpha_signature, alpha_count_sketch, count_sketch_depth in core_values:
            params = replace(
                base_params,
                alpha_bucket=float(alpha_bucket),
                alpha_signature=float(alpha_signature),
                alpha_count_sketch=float(alpha_count_sketch),
                count_sketch_depth=int(count_sketch_depth),
                **overrides,
            )
            if balanced_codeword_capacity(params.signature_length) < params.n:
                continue
            config_id = config_identifier(profile_name, params)
            configs.append(BenchmarkConfig(config_id=config_id, benchmark_profile=profile_name, params=params))
    configs.sort(key=lambda config: (measurement_count(config.params), config.config_id))
    return configs


def run_suite(
    configs: list[BenchmarkConfig],
    family: BenchmarkFamily,
    signal_seeds: list[int],
    *,
    sketch_seeds: list[int],
    include_timing: bool,
) -> list[dict[str, float | int | bool | str]]:
    rows: list[dict[str, float | int | bool | str]] = []
    for config_index, config in enumerate(configs):
        for sketch_seed in sketch_seeds:
            family_rows = run_parameter_grid(
                [config.params],
                family.factory,
                signal_seeds,
                base_plan_seed=sketch_seed * 1_000_000 + config_index * 10_000,
                include_timing=include_timing,
            )
            for row in family_rows:
                row['config_id'] = config.config_id
                row['benchmark_profile'] = config.benchmark_profile
                row['signal_family'] = family.name
                row['sketch_seed'] = sketch_seed
                row['c_constant'] = c_constant(config.params)
                row['success_r_le_2'] = bool(float(row['normalized_l2_over_tail']) <= 2.0)
                for key, value in family.metadata.items():
                    row[key] = value
                rows.append(row)
    return rows


def mean_value(rows: list[dict[str, float | int | bool | str]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def summarize_rows(rows: list[dict[str, float | int | bool | str]]) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]]]:
    rows_by_config: dict[str, list[dict[str, float | int | bool | str]]] = defaultdict(list)
    for row in rows:
        rows_by_config[str(row['config_id'])].append(row)

    trial_summaries: list[dict[str, float | int | str]] = []
    config_summaries: list[dict[str, float | int | str]] = []

    for config_id, config_rows in rows_by_config.items():
        row0 = config_rows[0]
        grouped_by_sketch: dict[int, list[dict[str, float | int | bool | str]]] = defaultdict(list)
        for row in config_rows:
            grouped_by_sketch[int(row['sketch_seed'])].append(row)

        for sketch_seed, sketch_rows in sorted(grouped_by_sketch.items()):
            ratios = [float(row['normalized_l2_over_tail']) for row in sketch_rows]
            trial_summaries.append(
                {
                    'config_id': config_id,
                    'benchmark_profile': str(row0['benchmark_profile']),
                    'sketch_seed': sketch_seed,
                    'n': int(row0['n']),
                    'k': int(row0['k']),
                    'measurement_count': int(row0['measurement_count']),
                    'c_constant': float(row0['c_constant']),
                    'signal_trials': len(sketch_rows),
                    'success_rate': mean_value(sketch_rows, 'success_r_le_2'),
                    'r_median': float(median(ratios)),
                    'r_p90': quantile(ratios, 0.9),
                    'r_mean': float(mean(ratios)),
                }
            )

        ratios = [float(row['normalized_l2_over_tail']) for row in config_rows]
        config_summaries.append(
            {
                'config_id': config_id,
                'benchmark_profile': str(row0['benchmark_profile']),
                'n': int(row0['n']),
                'k': int(row0['k']),
                'epsilon': float(row0['epsilon']),
                'alpha_bucket': float(row0['alpha_bucket']),
                'alpha_signature': float(row0['alpha_signature']),
                'alpha_count_sketch': float(row0['alpha_count_sketch']),
                'count_sketch_depth': int(row0['count_sketch_depth']),
                'theta_accept': float(row0['theta_accept']),
                'beta_output': float(row0['beta_output']),
                'alpha_sample': float(row0['alpha_sample']),
                'c0': int(row0['c0']),
                'tail_repetitions': int(row0['tail_repetitions']),
                'decode_max_distance_fraction': float(row0['decode_max_distance_fraction']),
                'measurement_count': int(row0['measurement_count']),
                'bucket_measurements': int(row0['bucket_measurements']),
                'count_sketch_measurements': int(row0['count_sketch_measurements']),
                'tail_measurements': int(row0['tail_measurements']),
                'c_constant': float(row0['c_constant']),
                'trial_count': len(config_rows),
                'sketch_seed_count': len(grouped_by_sketch),
                'success_rate': mean_value(config_rows, 'success_r_le_2'),
                'r_mean': float(mean(ratios)),
                'r_median': float(median(ratios)),
                'r_p90': quantile(ratios, 0.9),
                'r_p95': quantile(ratios, 0.95),
                'support_recall_mean': mean_value(config_rows, 'support_recall'),
                'query_fraction_mean': mean_value(config_rows, 'query_fraction'),
                'candidate_fraction_mean': mean_value(config_rows, 'candidate_fraction'),
                'decoder_work_mean': mean_value(config_rows, 'decoder_work'),
                'recover_time_seconds_mean': mean_value(config_rows, 'recover_time_seconds'),
                'total_time_seconds_mean': mean_value(config_rows, 'total_time_seconds'),
            }
        )

    config_summaries.sort(key=lambda summary: (float(summary['c_constant']), str(summary['config_id'])))
    trial_summaries.sort(key=lambda summary: (str(summary['config_id']), int(summary['sketch_seed'])))
    return config_summaries, trial_summaries


def select_configs(
    summaries: list[dict[str, float | int | str]],
    *,
    top_configs: int,
    success_threshold: float,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str]]:
    feasible = [summary for summary in summaries if float(summary['success_rate']) >= success_threshold]
    if feasible:
        ordered = sorted(
            feasible,
            key=lambda summary: (
                float(summary['c_constant']),
                float(summary['r_p90']),
                float(summary['r_median']),
                float(summary['query_fraction_mean']),
                str(summary['config_id']),
            ),
        )
        return ordered[:top_configs], {
            'selection_mode': 'success-threshold',
            'success_threshold': success_threshold,
            'selected_count': min(top_configs, len(ordered)),
        }

    ordered = sorted(
        summaries,
        key=lambda summary: (
            float(summary['c_constant']),
            float(summary['r_p90']),
            float(summary['r_median']),
            str(summary['config_id']),
        ),
    )
    return ordered[:top_configs], {
        'selection_mode': 'fallback-by-c-constant',
        'success_threshold': success_threshold,
        'selected_count': min(top_configs, len(ordered)),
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


def plot_search_tradeoff(
    summaries: list[dict[str, float | int | str]],
    selected_ids: set[str],
    path: Path,
) -> None:
    profile_colors = {
        'strict-threshold': '#005f73',
        'balanced-threshold': '#9b2226',
        'permissive-threshold': '#ca6702',
    }
    plt.figure(figsize=(8.0, 5.0))
    for profile_name, color in profile_colors.items():
        subset = [summary for summary in summaries if str(summary['benchmark_profile']) == profile_name]
        if not subset:
            continue
        plt.scatter(
            [float(summary['c_constant']) for summary in subset],
            [float(summary['success_rate']) for summary in subset],
            label=profile_name,
            alpha=0.75,
            s=28,
            c=color,
        )
    selected = [summary for summary in summaries if str(summary['config_id']) in selected_ids]
    if selected:
        plt.scatter(
            [float(summary['c_constant']) for summary in selected],
            [float(summary['success_rate']) for summary in selected],
            marker='*',
            s=220,
            c='#001219',
            label='selected',
            zorder=5,
        )
    plt.xlabel('Measured constant C = m / (k log2 n)')
    plt.ylabel('Empirical success rate for R <= 2')
    plt.title('Small-n search: constant C vs. success rate')
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_search_quality(
    summaries: list[dict[str, float | int | str]],
    selected_ids: set[str],
    path: Path,
) -> None:
    profile_colors = {
        'strict-threshold': '#005f73',
        'balanced-threshold': '#9b2226',
        'permissive-threshold': '#ca6702',
    }
    plt.figure(figsize=(8.0, 5.0))
    for profile_name, color in profile_colors.items():
        subset = [summary for summary in summaries if str(summary['benchmark_profile']) == profile_name]
        if not subset:
            continue
        plt.scatter(
            [float(summary['c_constant']) for summary in subset],
            [float(summary['r_p90']) for summary in subset],
            label=profile_name,
            alpha=0.75,
            s=28,
            c=color,
        )
    selected = [summary for summary in summaries if str(summary['config_id']) in selected_ids]
    if selected:
        plt.scatter(
            [float(summary['c_constant']) for summary in selected],
            [float(summary['r_p90']) for summary in selected],
            marker='*',
            s=220,
            c='#001219',
            label='selected',
            zorder=5,
        )
    plt.xlabel('Measured constant C = m / (k log2 n)')
    plt.ylabel('90th percentile of R')
    plt.title('Small-n search: constant C vs. upper-tail recovery ratio')
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_scaleup_quality(
    summaries: list[dict[str, float | int | str]],
    selected_ids: list[str],
    path: Path,
) -> None:
    metrics = ['success_rate', 'r_median', 'r_p90']
    labels = ['success rate', 'median R', '90th percentile R']
    x = np.arange(len(metrics), dtype=float)
    width = 0.25
    colors = ['#0a9396', '#bb3e03', '#6c757d']

    plt.figure(figsize=(8.5, 5.0))
    for index, config_id in enumerate(selected_ids):
        subset = next((summary for summary in summaries if str(summary['config_id']) == config_id), None)
        if subset is None:
            continue
        heights = [float(subset[key]) for key in metrics]
        plt.bar(x + width * index, heights, width=width, label=config_id, color=colors[index % len(colors)])

    plt.xticks(x + width * max(0, len(selected_ids) - 1) / 2.0, labels)
    plt.title('Scale-up validation on the compressible benchmark')
    plt.grid(axis='y', alpha=0.25)
    plt.legend(frameon=False, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description='Run the compressible Fischer2025 benchmark from the methods note.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--small-n', type=int, default=256)
    parser.add_argument('--small-k', type=int, default=40)
    parser.add_argument('--large-n', type=int, default=10_000)
    parser.add_argument('--large-k', type=int, default=40)
    parser.add_argument('--mid-n', type=int, default=512)
    parser.add_argument('--mid-k', type=int, default=40)
    parser.add_argument('--epsilon', type=float, default=1.0)
    parser.add_argument('--signal-seeds-small', default='1,2,3,4,5,6,7,8,9,10')
    parser.add_argument('--signal-seeds-large', default='21,22,23,24,25,26,27,28,29,30')
    parser.add_argument('--sketch-seeds-small', default='101,102,103,104,105,106')
    parser.add_argument('--sketch-seeds-large', default='201,202,203,204,205,206')
    parser.add_argument('--top-configs', type=int, default=3)
    parser.add_argument('--success-threshold', type=float, default=0.9)
    parser.add_argument('--core-limit', type=int, default=None)
    parser.add_argument('--profile-limit', type=int, default=None)
    parser.add_argument('--head-amplitude', type=float, default=1.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--noise-fraction', type=float, default=0.15)
    parser.add_argument('--mid-resweep-if-large-success-below', type=float, default=0.75)
    args = parser.parse_args()

    output_dir = args.output_dir
    data_dir = output_dir / 'data'
    figures_dir = output_dir / 'figures'
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    family = build_benchmark_family(
        head_amplitude=args.head_amplitude,
        shoulder_ratio=args.shoulder_ratio,
        shoulder_decay=args.shoulder_decay,
        noise_fraction=args.noise_fraction,
    )

    small_base_params = Fischer2025Parameters(
        n=args.small_n,
        k=args.small_k,
        epsilon=args.epsilon,
        d_hash=3,
        alpha_bucket=1.0,
        alpha_signature=1.0,
        alpha_count_sketch=1.0,
        count_sketch_depth=5,
        theta_accept=1.5,
        beta_output=3.0,
        alpha_sample=8.0,
        c0=128,
        tail_repetitions=9,
        decode_max_distance_fraction=0.15,
        compute_code_distance_diagnostics=False,
    )
    configs = build_configs(small_base_params, core_limit=args.core_limit, profile_limit=args.profile_limit)

    small_rows = run_suite(
        configs,
        family,
        parse_int_csv(args.signal_seeds_small),
        sketch_seeds=parse_int_csv(args.sketch_seeds_small),
        include_timing=True,
    )
    small_config_summaries, small_trial_summaries = summarize_rows(small_rows)
    selected_summaries, selection_metadata = select_configs(
        small_config_summaries,
        top_configs=args.top_configs,
        success_threshold=args.success_threshold,
    )
    selected_ids = [str(summary['config_id']) for summary in selected_summaries]

    large_configs = []
    for summary in selected_summaries:
        params = Fischer2025Parameters(
            n=args.large_n,
            k=args.large_k,
            epsilon=float(summary['epsilon']),
            d_hash=3,
            alpha_bucket=float(summary['alpha_bucket']),
            alpha_signature=float(summary['alpha_signature']),
            alpha_count_sketch=float(summary['alpha_count_sketch']),
            count_sketch_depth=int(summary['count_sketch_depth']),
            theta_accept=float(summary['theta_accept']),
            beta_output=3.0,
            alpha_sample=float(summary['alpha_sample']),
            c0=128,
            tail_repetitions=int(summary['tail_repetitions']),
            decode_max_distance_fraction=float(summary['decode_max_distance_fraction']),
            compute_code_distance_diagnostics=False,
        )
        large_configs.append(BenchmarkConfig(config_id=str(summary['config_id']), benchmark_profile=str(summary['benchmark_profile']), params=params))

    large_rows = run_suite(
        large_configs,
        family,
        parse_int_csv(args.signal_seeds_large),
        sketch_seeds=parse_int_csv(args.sketch_seeds_large),
        include_timing=True,
    )
    large_config_summaries, large_trial_summaries = summarize_rows(large_rows)

    need_mid_resweep = any(float(summary['success_rate']) < args.mid_resweep_if_large_success_below for summary in large_config_summaries)
    mid_rows: list[dict[str, float | int | bool | str]] = []
    mid_config_summaries: list[dict[str, float | int | str]] = []
    mid_trial_summaries: list[dict[str, float | int | str]] = []
    mid_selected_summaries: list[dict[str, float | int | str]] = []
    mid_large_rows: list[dict[str, float | int | bool | str]] = []
    mid_large_config_summaries: list[dict[str, float | int | str]] = []
    mid_large_trial_summaries: list[dict[str, float | int | str]] = []

    if need_mid_resweep:
        mid_base_params = replace(small_base_params, n=args.mid_n, k=args.mid_k)
        mid_configs = build_configs(mid_base_params, core_limit=args.core_limit, profile_limit=args.profile_limit)
        mid_rows = run_suite(
            mid_configs,
            family,
            parse_int_csv(args.signal_seeds_small),
            sketch_seeds=parse_int_csv(args.sketch_seeds_small),
            include_timing=True,
        )
        mid_config_summaries, mid_trial_summaries = summarize_rows(mid_rows)
        mid_selected_summaries, _ = select_configs(
            mid_config_summaries,
            top_configs=args.top_configs,
            success_threshold=args.success_threshold,
        )
        mid_large_configs = []
        for summary in mid_selected_summaries:
            params = Fischer2025Parameters(
                n=args.large_n,
                k=args.large_k,
                epsilon=float(summary['epsilon']),
                d_hash=3,
                alpha_bucket=float(summary['alpha_bucket']),
                alpha_signature=float(summary['alpha_signature']),
                alpha_count_sketch=float(summary['alpha_count_sketch']),
                count_sketch_depth=int(summary['count_sketch_depth']),
                theta_accept=float(summary['theta_accept']),
                beta_output=3.0,
                alpha_sample=float(summary['alpha_sample']),
                c0=128,
                tail_repetitions=int(summary['tail_repetitions']),
                decode_max_distance_fraction=float(summary['decode_max_distance_fraction']),
                compute_code_distance_diagnostics=False,
            )
            mid_large_configs.append(BenchmarkConfig(config_id=str(summary['config_id']), benchmark_profile=str(summary['benchmark_profile']), params=params))
        mid_large_rows = run_suite(
            mid_large_configs,
            family,
            parse_int_csv(args.signal_seeds_large),
            sketch_seeds=parse_int_csv(args.sketch_seeds_large),
            include_timing=True,
        )
        mid_large_config_summaries, mid_large_trial_summaries = summarize_rows(mid_large_rows)

    write_csv(data_dir / 'fischer2025-compressible-small-trials.csv', small_rows)
    write_csv(data_dir / 'fischer2025-compressible-small-summary.csv', small_config_summaries)
    write_csv(data_dir / 'fischer2025-compressible-small-sketch-summary.csv', small_trial_summaries)
    write_csv(data_dir / 'fischer2025-compressible-large-trials.csv', large_rows)
    write_csv(data_dir / 'fischer2025-compressible-large-summary.csv', large_config_summaries)
    write_csv(data_dir / 'fischer2025-compressible-large-sketch-summary.csv', large_trial_summaries)
    if need_mid_resweep:
        write_csv(data_dir / 'fischer2025-compressible-mid-trials.csv', mid_rows)
        write_csv(data_dir / 'fischer2025-compressible-mid-summary.csv', mid_config_summaries)
        write_csv(data_dir / 'fischer2025-compressible-mid-sketch-summary.csv', mid_trial_summaries)
        write_csv(data_dir / 'fischer2025-compressible-mid-large-trials.csv', mid_large_rows)
        write_csv(data_dir / 'fischer2025-compressible-mid-large-summary.csv', mid_large_config_summaries)
        write_csv(data_dir / 'fischer2025-compressible-mid-large-sketch-summary.csv', mid_large_trial_summaries)

    plot_search_tradeoff(small_config_summaries, set(selected_ids), figures_dir / 'fischer2025-compressible-c-vs-success.png')
    plot_search_quality(small_config_summaries, set(selected_ids), figures_dir / 'fischer2025-compressible-c-vs-rp90.png')
    if selected_ids:
        plot_scaleup_quality(large_config_summaries, selected_ids, figures_dir / 'fischer2025-compressible-large-scale.png')

    summary_payload = {
        'small_problem': {
            'n': args.small_n,
            'k': args.small_k,
            'epsilon': args.epsilon,
            'signal_seeds': parse_int_csv(args.signal_seeds_small),
            'sketch_seeds': parse_int_csv(args.sketch_seeds_small),
        },
        'large_problem': {
            'n': args.large_n,
            'k': args.large_k,
            'epsilon': args.epsilon,
            'signal_seeds': parse_int_csv(args.signal_seeds_large),
            'sketch_seeds': parse_int_csv(args.sketch_seeds_large),
        },
        'mid_problem': {'n': args.mid_n, 'k': args.mid_k},
        'core_grid': CORE_GRID,
        'profile_overrides': PROFILE_OVERRIDES if args.profile_limit is None else PROFILE_OVERRIDES[:args.profile_limit],
        'family': family.metadata | {'name': family.name},
        'selection': selection_metadata,
        'selected_configs': selected_summaries,
        'need_mid_resweep': need_mid_resweep,
        'mid_selected_configs': mid_selected_summaries,
    }
    (data_dir / 'fischer2025-compressible-summary.json').write_text(json.dumps(summary_payload, indent=2, sort_keys=True))

    print(f'wrote {len(small_rows)} small-search trial rows and {len(large_rows)} large-scale trial rows to {data_dir}')
    if need_mid_resweep:
        print(f'mid-size resweep triggered: wrote {len(mid_rows)} mid-search rows and {len(mid_large_rows)} mid-selected large-scale rows')
    if selected_summaries:
        print('selected configs:')
        for summary in selected_summaries:
            print(
                '  ',
                summary['config_id'],
                'C=',
                f"{float(summary['c_constant']):.3f}",
                'success=',
                f"{float(summary['success_rate']):.3f}",
                'median_R=',
                f"{float(summary['r_median']):.3f}",
                'p90_R=',
                f"{float(summary['r_p90']):.3f}",
            )
    else:
        print('no configs selected')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
