#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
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
from fastcs.signals import generate_compressible_two_block_signal
from fastcs.study import measurement_count, run_parameter_grid
from fastcs.tail_estimation import normalize_tail_estimation_model


# Warning: this scaling benchmark still uses dense legacy signal materialization.
# The sparse fast-tier experiment path lives in the compact-signal runners.


SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class BenchmarkFamily:
    name: str
    metadata: dict[str, int | float | str]
    factory: SignalFactory


@dataclass(frozen=True)
class StructuredConfig:
    config_id: str
    stage: str
    profile_name: str
    params: Fischer2025Parameters
    schedule_count_sketch: float
    schedule_tail: float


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


def parse_int_csv(text: str) -> list[int]:
    return [int(piece.strip()) for piece in text.split(',') if piece.strip()]


def parse_float_csv(text: str) -> list[float]:
    return [float(piece.strip()) for piece in text.split(',') if piece.strip()]


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    return float(np.quantile(np.asarray(values, dtype=float), q))


def slug_float(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace('.', 'p')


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


def scheduled_depth(multiplier: float, n: int) -> int:
    return max(1, int(np.ceil(multiplier * np.log2(max(n, 2)))))


def scheduled_tail_repetitions(multiplier: float, n: int) -> int:
    return max(1, int(np.ceil(multiplier * np.log2(max(n, 2)))))


def c_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / (params.k * np.log2(max(params.n, 2))))


def config_identifier(profile_name: str, params: Fischer2025Parameters, c_r: float, c_tail: float) -> str:
    return '-'.join(
        [
            profile_name,
            f'ab{slug_float(params.alpha_bucket)}',
            f'acs{slug_float(params.alpha_count_sketch)}',
            f'cr{slug_float(c_r)}',
            f'ct{slug_float(c_tail)}',
            f'red{slug_float(params.structured_redundancy_factor)}',
            f'sym{params.structured_min_symbol_errors}',
            f'theta{slug_float(params.theta_accept)}',
            f'sample{slug_float(params.alpha_sample)}',
            f'decode{slug_float(params.decode_max_distance_fraction)}',
        ]
    )


def build_params(
    *,
    n: int,
    k: int,
    epsilon: float,
    alpha_bucket: float,
    alpha_count_sketch: float,
    c_r: float,
    c_tail: float,
    redundancy_factor: float,
    min_symbol_errors: int,
    profile: dict[str, float | str],
    tail_estimation_model: str,
) -> Fischer2025Parameters:
    return Fischer2025Parameters(
        n=n,
        k=k,
        epsilon=epsilon,
        d_hash=3,
        coding_scheme='structured-balanced',
        alpha_bucket=alpha_bucket,
        alpha_signature=1.0,
        structured_redundancy_factor=redundancy_factor,
        structured_min_symbol_errors=min_symbol_errors,
        structured_min_inner_distance=4,
        alpha_count_sketch=alpha_count_sketch,
        count_sketch_depth=scheduled_depth(c_r, n),
        theta_accept=float(profile['theta_accept']),
        beta_output=3.0,
        alpha_sample=float(profile['alpha_sample']),
        c0=128,
        tail_estimation_model=tail_estimation_model,
        tail_repetitions=scheduled_tail_repetitions(c_tail, n),
        decode_max_distance_fraction=float(profile['decode_max_distance_fraction']),
        compute_code_distance_diagnostics=False,
    )


def run_configs(
    configs: list[StructuredConfig],
    family: BenchmarkFamily,
    signal_seeds: list[int],
    sketch_seeds: list[int],
) -> list[dict[str, float | int | bool | str]]:
    rows: list[dict[str, float | int | bool | str]] = []
    for config_index, config in enumerate(configs):
        for sketch_seed in sketch_seeds:
            config_rows = run_parameter_grid(
                [config.params],
                family.factory,
                signal_seeds,
                base_plan_seed=sketch_seed * 1_000_000 + config_index * 10_000,
                include_timing=True,
            )
            for row in config_rows:
                row['config_id'] = config.config_id
                row['stage'] = config.stage
                row['benchmark_profile'] = config.profile_name
                row['schedule_count_sketch'] = config.schedule_count_sketch
                row['schedule_tail'] = config.schedule_tail
                row['structured_redundancy_factor'] = config.params.structured_redundancy_factor
                row['structured_min_symbol_errors'] = config.params.structured_min_symbol_errors
                row['signature_length'] = config.params.signature_length
                row['c_constant'] = c_constant(config.params)
                row['success_r_le_2'] = bool(float(row['normalized_l2_over_tail']) <= 2.0)
                for key, value in family.metadata.items():
                    row[key] = value
                rows.append(row)
    return rows


def mean_value(rows: list[dict[str, float | int | bool | str]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def summarize_rows(rows: list[dict[str, float | int | bool | str]]) -> list[dict[str, float | int | str]]:
    rows_by_config: dict[str, list[dict[str, float | int | bool | str]]] = defaultdict(list)
    for row in rows:
        rows_by_config[str(row['config_id'])].append(row)

    summaries: list[dict[str, float | int | str]] = []
    for config_id, config_rows in rows_by_config.items():
        row0 = config_rows[0]
        ratios = [float(row['normalized_l2_over_tail']) for row in config_rows]
        summaries.append(
            {
                'config_id': config_id,
                'stage': str(row0['stage']),
                'benchmark_profile': str(row0['benchmark_profile']),
                'n': int(row0['n']),
                'k': int(row0['k']),
                'epsilon': float(row0['epsilon']),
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
                'c_constant': float(row0['c_constant']),
                'trial_count': len(config_rows),
                'success_rate': mean_value(config_rows, 'success_r_le_2'),
                'r_mean': float(mean(ratios)),
                'r_median': float(median(ratios)),
                'r_p90': quantile(ratios, 0.9),
                'r_p95': quantile(ratios, 0.95),
                'support_recall_mean': mean_value(config_rows, 'support_recall'),
                'candidate_fraction_mean': mean_value(config_rows, 'candidate_fraction'),
                'query_fraction_mean': mean_value(config_rows, 'query_fraction'),
                'decoder_work_mean': mean_value(config_rows, 'decoder_work'),
                'recover_time_seconds_mean': mean_value(config_rows, 'recover_time_seconds'),
                'total_time_seconds_mean': mean_value(config_rows, 'total_time_seconds'),
            }
        )
    summaries.sort(key=lambda row: (float(row['c_constant']), float(-float(row['success_rate'])) if False else 0.0, str(row['config_id'])))
    return summaries


def select_top(
    summaries: list[dict[str, float | int | str]],
    *,
    top_n: int,
    success_threshold: float,
) -> list[dict[str, float | int | str]]:
    feasible = [summary for summary in summaries if float(summary['success_rate']) >= success_threshold]
    pool = feasible if feasible else summaries
    ordered = sorted(
        pool,
        key=lambda summary: (
            float(summary['c_constant']),
            float(summary['r_p90']),
            float(summary['r_median']),
            str(summary['config_id']),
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
    colors = {'strict-threshold': '#005f73', 'balanced-threshold': '#9b2226'}
    plt.figure(figsize=(8.0, 5.0))
    for profile_name, color in colors.items():
        subset = [summary for summary in summaries if str(summary['benchmark_profile']) == profile_name]
        if not subset:
            continue
        plt.scatter(
            [float(summary['c_constant']) for summary in subset],
            [float(summary['success_rate']) for summary in subset],
            s=24,
            alpha=0.75,
            label=profile_name,
            c=color,
        )
    plt.xlabel('Measured constant C = m / (k log2 n)')
    plt.ylabel('Empirical success rate for R <= 2')
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def build_stage_a_configs(args: argparse.Namespace) -> list[StructuredConfig]:
    configs: list[StructuredConfig] = []
    for profile in PROFILE_OVERRIDES:
        if str(profile['profile_name']) != 'strict-threshold':
            continue
        for alpha_count_sketch in parse_float_csv(args.stage_a_alpha_count_sketches):
            for c_r in parse_float_csv(args.stage_a_c_rs):
                for c_tail in parse_float_csv(args.stage_a_c_tails):
                    for redundancy_factor in parse_float_csv(args.redundancy_factors):
                        for min_symbol_errors in parse_int_csv(args.min_symbol_errors):
                            params = build_params(
                                n=args.search_n,
                                k=args.search_k,
                                epsilon=args.epsilon,
                                alpha_bucket=args.stage_a_alpha_bucket,
                                alpha_count_sketch=alpha_count_sketch,
                                c_r=c_r,
                                c_tail=c_tail,
                                redundancy_factor=redundancy_factor,
                                min_symbol_errors=min_symbol_errors,
                                profile=profile,
                                tail_estimation_model=args.tail_estimation_model,
                            )
                            configs.append(
                                StructuredConfig(
                                    config_id=config_identifier(str(profile['profile_name']), params, c_r, c_tail),
                                    stage='stage-a-code-calibration',
                                    profile_name=str(profile['profile_name']),
                                    params=params,
                                    schedule_count_sketch=c_r,
                                    schedule_tail=c_tail,
                                )
                            )
    configs.sort(key=lambda config: (measurement_count(config.params), config.config_id))
    return configs


def build_stage_b_configs(args: argparse.Namespace, code_summaries: list[dict[str, float | int | str]]) -> list[StructuredConfig]:
    configs: list[StructuredConfig] = []
    seen: set[str] = set()
    for code_summary in code_summaries:
        redundancy_factor = float(code_summary['structured_redundancy_factor'])
        min_symbol_errors = int(code_summary['structured_min_symbol_errors'])
        for profile in PROFILE_OVERRIDES:
            for alpha_bucket in parse_float_csv(args.alpha_buckets):
                for alpha_count_sketch in parse_float_csv(args.alpha_count_sketches):
                    for c_r in parse_float_csv(args.c_rs):
                        for c_tail in parse_float_csv(args.c_tails):
                            params = build_params(
                                n=args.search_n,
                                k=args.search_k,
                                epsilon=args.epsilon,
                                alpha_bucket=alpha_bucket,
                                alpha_count_sketch=alpha_count_sketch,
                                c_r=c_r,
                                c_tail=c_tail,
                                redundancy_factor=redundancy_factor,
                                min_symbol_errors=min_symbol_errors,
                                profile=profile,
                                tail_estimation_model=args.tail_estimation_model,
                            )
                            config_id = config_identifier(str(profile['profile_name']), params, c_r, c_tail)
                            if config_id in seen:
                                continue
                            seen.add(config_id)
                            configs.append(
                                StructuredConfig(
                                    config_id=config_id,
                                    stage='stage-b-search',
                                    profile_name=str(profile['profile_name']),
                                    params=params,
                                    schedule_count_sketch=c_r,
                                    schedule_tail=c_tail,
                                )
                            )
    configs.sort(key=lambda config: (measurement_count(config.params), config.config_id))
    return configs


def lift_summary(
    summary: dict[str, float | int | str],
    *,
    n: int,
    k: int,
    stage: str,
    tail_estimation_model: str,
) -> StructuredConfig:
    profile_name = str(summary['benchmark_profile'])
    profile = next(profile for profile in PROFILE_OVERRIDES if str(profile['profile_name']) == profile_name)
    params = build_params(
        n=n,
        k=k,
        epsilon=float(summary['epsilon']),
        alpha_bucket=float(summary['alpha_bucket']),
        alpha_count_sketch=float(summary['alpha_count_sketch']),
        c_r=float(summary['schedule_count_sketch']),
        c_tail=float(summary['schedule_tail']),
        redundancy_factor=float(summary['structured_redundancy_factor']),
        min_symbol_errors=int(summary['structured_min_symbol_errors']),
        profile=profile,
        tail_estimation_model=tail_estimation_model,
    )
    return StructuredConfig(
        config_id=config_identifier(profile_name, params, float(summary['schedule_count_sketch']), float(summary['schedule_tail'])),
        stage=stage,
        profile_name=profile_name,
        params=params,
        schedule_count_sketch=float(summary['schedule_count_sketch']),
        schedule_tail=float(summary['schedule_tail']),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='Run the structured-balanced scaling benchmark for the compressible Fischer2025 study.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--search-n', type=int, default=2048)
    parser.add_argument('--search-k', type=int, default=40)
    parser.add_argument('--refine-n', type=int, default=8192)
    parser.add_argument('--refine-k', type=int, default=40)
    parser.add_argument('--large-n', type=int, default=100000)
    parser.add_argument('--large-ks', default='40,100,1000')
    parser.add_argument('--epsilon', type=float, default=1.0)
    parser.add_argument('--signal-seeds-search', default='1,2,3,4,5,6,7,8')
    parser.add_argument('--sketch-seeds-search', default='101,102,103,104')
    parser.add_argument('--signal-seeds-refine', default='11,12,13,14,15,16,17,18,19,20,21,22')
    parser.add_argument('--sketch-seeds-refine', default='201,202,203,204')
    parser.add_argument('--signal-seeds-large', default='31,32,33,34,35,36,37,38,39,40,41,42')
    parser.add_argument('--sketch-seeds-large', default='301,302,303,304')
    parser.add_argument('--success-threshold', type=float, default=0.9)
    parser.add_argument('--stage-a-alpha-bucket', type=float, default=2.0)
    parser.add_argument('--stage-a-alpha-count-sketches', default='1.5,2.0')
    parser.add_argument('--stage-a-c-rs', default='0.25,0.4,0.55,0.7')
    parser.add_argument('--stage-a-c-tails', default='0.1,0.2,0.35,0.5')
    parser.add_argument('--redundancy-factors', default='1.4,1.6,1.8,2.0,2.25,2.5,3.0')
    parser.add_argument('--min-symbol-errors', default='1,2,3')
    parser.add_argument('--stage-a-top', type=int, default=3)
    parser.add_argument('--alpha-buckets', default='1.5,2.0,2.5,3.0')
    parser.add_argument('--alpha-count-sketches', default='1.0,1.5,2.0')
    parser.add_argument('--c-rs', default='0.25,0.4,0.55,0.7,0.9')
    parser.add_argument('--c-tails', default='0.1,0.2,0.35,0.5,0.75')
    parser.add_argument('--stage-b-top', type=int, default=12)
    parser.add_argument('--refine-top', type=int, default=4)
    parser.add_argument('--head-amplitude', type=float, default=1.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--noise-fraction', type=float, default=0.15)
    parser.add_argument(
        '--tail-estimation-model',
        type=normalize_tail_estimation_model,
        metavar='{default,alpha-calibrated,alpha-hit-calibrated}',
        default='default',
        help="tail-estimator calibration mode; 'legacy' is accepted as an alias for 'default'",
    )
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

    stage_a_configs = build_stage_a_configs(args)
    stage_a_rows = run_configs(stage_a_configs, family, parse_int_csv(args.signal_seeds_search), parse_int_csv(args.sketch_seeds_search))
    stage_a_summary = summarize_rows(stage_a_rows)
    stage_a_selected = select_top(stage_a_summary, top_n=args.stage_a_top, success_threshold=args.success_threshold)

    stage_b_configs = build_stage_b_configs(args, stage_a_selected)
    stage_b_rows = run_configs(stage_b_configs, family, parse_int_csv(args.signal_seeds_search), parse_int_csv(args.sketch_seeds_search))
    stage_b_summary = summarize_rows(stage_b_rows)
    stage_b_selected = select_top(stage_b_summary, top_n=args.stage_b_top, success_threshold=args.success_threshold)

    refine_configs = [
        lift_summary(
            summary,
            n=args.refine_n,
            k=args.refine_k,
            stage='stage-c-refine',
            tail_estimation_model=args.tail_estimation_model,
        )
        for summary in stage_b_selected
    ]
    refine_rows = run_configs(refine_configs, family, parse_int_csv(args.signal_seeds_refine), parse_int_csv(args.sketch_seeds_refine))
    refine_summary = summarize_rows(refine_rows)
    refine_selected = select_top(refine_summary, top_n=args.refine_top, success_threshold=args.success_threshold)

    large_rows: list[dict[str, float | int | bool | str]] = []
    large_summaries_by_k: dict[int, list[dict[str, float | int | str]]] = {}
    for k in parse_int_csv(args.large_ks):
        configs = [
            lift_summary(
                summary,
                n=args.large_n,
                k=k,
                stage=f'large-k-{k}',
                tail_estimation_model=args.tail_estimation_model,
            )
            for summary in refine_selected
        ]
        rows = run_configs(configs, family, parse_int_csv(args.signal_seeds_large), parse_int_csv(args.sketch_seeds_large))
        large_rows.extend(rows)
        large_summaries_by_k[k] = summarize_rows(rows)

    write_csv(data_dir / 'stage-a-code-calibration-trials.csv', stage_a_rows)
    write_csv(data_dir / 'stage-a-code-calibration-summary.csv', stage_a_summary)
    write_csv(data_dir / 'stage-b-search-trials.csv', stage_b_rows)
    write_csv(data_dir / 'stage-b-search-summary.csv', stage_b_summary)
    write_csv(data_dir / 'stage-c-refine-trials.csv', refine_rows)
    write_csv(data_dir / 'stage-c-refine-summary.csv', refine_summary)
    for k, summaries in large_summaries_by_k.items():
        k_rows = [row for row in large_rows if int(row['k']) == k]
        write_csv(data_dir / f'large-n-k{k}-trials.csv', k_rows)
        write_csv(data_dir / f'large-n-k{k}-summary.csv', summaries)

    plot_success_vs_constant(stage_a_summary, figures_dir / 'stage-a-code-calibration-success.png', 'Stage A: code calibration at n=2048')
    plot_success_vs_constant(stage_b_summary, figures_dir / 'stage-b-search-success.png', 'Stage B: structured scaling search at n=2048')
    plot_success_vs_constant(refine_summary, figures_dir / 'stage-c-refine-success.png', f'Stage C: refined search at n={args.refine_n}')
    for k, summaries in large_summaries_by_k.items():
        plot_success_vs_constant(summaries, figures_dir / f'large-n-k{k}-success.png', f'Large-n validation at n={args.large_n}, k={k}')

    payload = {
        'family': family.metadata | {'name': family.name},
        'stage_a_selected': stage_a_selected,
        'stage_b_selected': stage_b_selected,
        'refine_selected': refine_selected,
        'large_summaries_by_k': {str(k): summaries for k, summaries in large_summaries_by_k.items()},
    }
    (data_dir / 'summary.json').write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f'stage-a configs={len(stage_a_configs)} selected={len(stage_a_selected)}')
    print(f'stage-b configs={len(stage_b_configs)} selected={len(stage_b_selected)}')
    print(f'refine configs={len(refine_configs)} selected={len(refine_selected)}')
    for k, summaries in large_summaries_by_k.items():
        print(f'large-n k={k} configs={len(summaries)}')
        for summary in summaries:
            print(
                '  ',
                summary['config_id'],
                'C=', f"{float(summary['c_constant']):.3f}",
                'success=', f"{float(summary['success_rate']):.3f}",
                'median_R=', f"{float(summary['r_median']):.3f}",
                'p90_R=', f"{float(summary['r_p90']):.3f}",
            )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
