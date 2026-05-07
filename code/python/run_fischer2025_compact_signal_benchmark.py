#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable

import numpy as np

from fastcs.compact_fast import (
    COMPACT_FAST_EXECUTION_TIER,
    compact_fast_runtime_contract,
    validate_compact_fast_params,
)
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import (
    SparseSignal,
    generate_compressible_two_block_gaussian_cloud_signal_model,
    generate_compressible_two_block_signal_model,
    generate_crowded_shoulder_signal_model,
    generate_exact_sparse_signal_model,
    generate_multiscale_block_signal_model,
    generate_underestimated_k_flat_signal_model,
    generate_underestimated_k_signal_model,
)
from fastcs.study import run_parameter_grid
from fastcs.tail_estimation import normalize_tail_estimation_model

SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], SparseSignal]


def parse_int_csv(text: str) -> list[int]:
    return [int(piece.strip()) for piece in text.split(',') if piece.strip()]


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


def build_signal_factory(args: argparse.Namespace) -> SignalFactory:
    def normalize(signal: SparseSignal) -> SparseSignal:
        return signal.normalized_to_l2_norm(args.target_signal_l2_norm)

    if args.signal_family == 'exact-sparse-model':
        return lambda params, rng: normalize(
            generate_exact_sparse_signal_model(
                params.n,
                params.k,
                rng,
                amplitude_low=args.amplitude_low,
                amplitude_high=args.amplitude_high,
            )
        )

    if args.signal_family == 'compressible-two-block-model':
        return lambda params, rng: normalize(
            generate_compressible_two_block_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_decay=args.shoulder_decay,
            )
        )

    if args.signal_family == 'compressible-two-block-gaussian-cloud-model':
        return lambda params, rng: normalize(
            generate_compressible_two_block_gaussian_cloud_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_decay=args.shoulder_decay,
                noise_fraction=args.noise_fraction,
                noise_support_log_factor=args.noise_support_log_factor,
            )
        )

    if args.signal_family == 'underestimated-k-model':
        return lambda params, rng: normalize(
            generate_underestimated_k_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=args.total_support_factor,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_end_ratio=args.shoulder_end_ratio,
            )
        )

    if args.signal_family == 'underestimated-k-flat-model':
        return lambda params, rng: normalize(
            generate_underestimated_k_flat_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=args.total_support_factor,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
            )
        )

    if args.signal_family == 'crowded-shoulder-model':
        return lambda params, rng: normalize(
            generate_crowded_shoulder_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                shoulder_multiplier=args.shoulder_multiplier,
                shoulder_gap=args.shoulder_gap,
                shoulder_jitter=args.shoulder_jitter,
            )
        )

    if args.signal_family == 'multiscale-block-model':
        return lambda params, rng: normalize(
            generate_multiscale_block_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=args.total_support_factor,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_end_ratio=args.shoulder_end_ratio,
            )
        )

    raise ValueError(f'unsupported compact signal family {args.signal_family!r}')


def signal_parameter_summary(args: argparse.Namespace) -> dict[str, int | float | str]:
    if args.signal_family == 'exact-sparse-model':
        summary = {
            'signal_family': args.signal_family,
            'amplitude_low': args.amplitude_low,
            'amplitude_high': args.amplitude_high,
        }
    elif args.signal_family == 'compressible-two-block-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'shoulder_decay': args.shoulder_decay,
        }
    elif args.signal_family == 'compressible-two-block-gaussian-cloud-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'shoulder_decay': args.shoulder_decay,
            'noise_fraction': args.noise_fraction,
            'noise_support_log_factor': args.noise_support_log_factor,
        }
    elif args.signal_family == 'underestimated-k-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'total_support_factor': args.total_support_factor,
            'shoulder_end_ratio': args.shoulder_end_ratio,
        }
    elif args.signal_family == 'underestimated-k-flat-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'shoulder_ratio': args.shoulder_ratio,
            'total_support_factor': args.total_support_factor,
        }
    elif args.signal_family == 'crowded-shoulder-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'shoulder_multiplier': args.shoulder_multiplier,
            'shoulder_gap': args.shoulder_gap,
            'shoulder_jitter': args.shoulder_jitter,
        }
    elif args.signal_family == 'multiscale-block-model':
        summary = {
            'signal_family': args.signal_family,
            'head_amplitude': args.head_amplitude,
            'total_support_factor': args.total_support_factor,
            'shoulder_ratio': args.shoulder_ratio,
            'shoulder_end_ratio': args.shoulder_end_ratio,
        }
    else:
        raise ValueError(f'unsupported compact signal family {args.signal_family!r}')
    summary['target_signal_l2_norm'] = args.target_signal_l2_norm
    return summary


def summarize_by_n(rows: list[dict[str, float | int | bool | str]]) -> list[dict[str, float | int]]:
    groups: dict[int, list[dict[str, float | int | bool | str]]] = defaultdict(list)
    for row in rows:
        groups[int(row['n'])].append(row)

    summaries: list[dict[str, float | int]] = []
    for n in sorted(groups):
        group = groups[n]
        summaries.append(
            {
                'n': n,
                'trial_count': len(group),
                'mean_signal_nnz': int(round(mean(int(row['signal_nnz']) for row in group))),
                'mean_signal_l2_norm': float(mean(float(row['signal_l2_norm']) for row in group)),
                'mean_support_recall': float(mean(float(row['support_recall']) for row in group)),
                'mean_normalized_l2_over_tail': float(mean(float(row['normalized_l2_over_tail']) for row in group)),
                'mean_measure_time_seconds': float(mean(float(row['measure_time_seconds']) for row in group)),
                'mean_recover_time_seconds': float(mean(float(row['recover_time_seconds']) for row in group)),
                'mean_total_time_seconds': float(mean(float(row['total_time_seconds']) for row in group)),
                'seed_only_fraction': float(mean(float(bool(row['seed_only_plan'])) for row in group)),
                'count_sketch_depth_mean': float(mean(float(row['count_sketch_depth']) for row in group)),
            }
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Run the strict compact-fast Fischer2025 benchmark tier without dense signal materialization. '
            'This tier accepts only sparse signal models and structured-balanced seed-only plans.'
        )
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--signal-family',
        choices=[
            'exact-sparse-model',
            'compressible-two-block-model',
            'compressible-two-block-gaussian-cloud-model',
            'underestimated-k-model',
            'underestimated-k-flat-model',
            'crowded-shoulder-model',
            'multiscale-block-model',
        ],
        default='exact-sparse-model',
    )
    parser.add_argument('--ns', default='1024,4096,16384')
    parser.add_argument('--signal-seeds', default='1,2,3')
    parser.add_argument('--sketch-seeds', default='101,102,103')

    parser.add_argument('--k', type=int, required=True)
    parser.add_argument('--epsilon', type=float, required=True)
    parser.add_argument('--d-hash', type=int, default=3)
    parser.add_argument('--coding-scheme', choices=['random-balanced', 'structured-balanced'], default='structured-balanced')
    parser.add_argument('--alpha-bucket', type=float, default=16.0)
    parser.add_argument('--alpha-signature', type=float, default=32.0)
    parser.add_argument('--structured-redundancy-factor', type=float, default=2.5)
    parser.add_argument('--structured-min-symbol-errors', type=int, default=2)
    parser.add_argument('--structured-min-inner-distance', type=int, default=4)
    parser.add_argument('--alpha-count-sketch', type=float, default=8.0)
    parser.add_argument(
        '--count-sketch-depth',
        type=float,
        default=1.0,
        help='Count-Sketch depth multiplier; actual depth is ceil(count_sketch_depth * log2(n)).',
    )
    parser.add_argument('--theta-accept', type=float, default=0.5)
    parser.add_argument('--beta-output', type=float, default=3.0)
    parser.add_argument('--alpha-sample', type=float, default=64.0)
    parser.add_argument('--c0', type=int, default=128)
    parser.add_argument(
        '--tail-estimation-model',
        type=normalize_tail_estimation_model,
        metavar='{default,alpha-calibrated,alpha-hit-calibrated}',
        default='default',
        help="tail-estimator calibration mode; 'legacy' is accepted as an alias for 'default'",
    )
    parser.add_argument('--tail-repetitions', type=int, default=9)
    parser.add_argument('--decode-max-distance-fraction', type=float, default=0.25)
    parser.add_argument('--disable-code-distance-diagnostics', action='store_true')

    parser.add_argument('--amplitude-low', type=float, default=3.0)
    parser.add_argument('--amplitude-high', type=float, default=5.0)
    parser.add_argument('--head-amplitude', type=float, default=1.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--shoulder-multiplier', type=float, default=2.0)
    parser.add_argument('--shoulder-gap', type=float, default=0.75)
    parser.add_argument('--shoulder-jitter', type=float, default=0.15)
    parser.add_argument('--total-support-factor', type=int, default=10)
    parser.add_argument('--shoulder-end-ratio', type=float, default=0.25)
    parser.add_argument('--noise-fraction', type=float, default=0.15)
    parser.add_argument('--noise-support-log-factor', type=float, default=0.25)
    parser.add_argument('--target-signal-l2-norm', type=float, default=1.0)
    args = parser.parse_args()

    ns = parse_int_csv(args.ns)
    signal_seeds = parse_int_csv(args.signal_seeds)
    sketch_seeds = parse_int_csv(args.sketch_seeds)

    parameter_sets = [
        Fischer2025Parameters(
            n=n,
            k=args.k,
            epsilon=args.epsilon,
            d_hash=args.d_hash,
            coding_scheme=args.coding_scheme,
            alpha_bucket=args.alpha_bucket,
            alpha_signature=args.alpha_signature,
            structured_redundancy_factor=args.structured_redundancy_factor,
            structured_min_symbol_errors=args.structured_min_symbol_errors,
            structured_min_inner_distance=args.structured_min_inner_distance,
            alpha_count_sketch=args.alpha_count_sketch,
            count_sketch_depth=max(1, int(math.ceil(float(args.count_sketch_depth) * math.log2(max(n, 2))))),
            theta_accept=args.theta_accept,
            beta_output=args.beta_output,
            alpha_sample=args.alpha_sample,
            c0=args.c0,
            tail_estimation_model=args.tail_estimation_model,
            tail_repetitions=args.tail_repetitions,
            decode_max_distance_fraction=args.decode_max_distance_fraction,
            compute_code_distance_diagnostics=not args.disable_code_distance_diagnostics,
        )
        for n in ns
    ]
    for params in parameter_sets:
        validate_compact_fast_params(params)
    signal_factory = build_signal_factory(args)

    rows: list[dict[str, float | int | bool | str]] = []
    for sketch_seed in sketch_seeds:
        sketch_rows = run_parameter_grid(
            parameter_sets,
            signal_factory,
            signal_seeds=signal_seeds,
            base_plan_seed=sketch_seed * 1_000_000,
            include_timing=True,
            execution_tier=COMPACT_FAST_EXECUTION_TIER,
        )
        for row in sketch_rows:
            row['sketch_seed'] = sketch_seed
            row.update(signal_parameter_summary(args))
        rows.extend(sketch_rows)

    write_csv(args.output, rows)
    summaries = summarize_by_n(rows)

    print(f'execution_tier={COMPACT_FAST_EXECUTION_TIER}')
    print(f'runtime_contract={compact_fast_runtime_contract()}')
    print(f'wrote {len(rows)} rows to {args.output}')
    for summary in summaries:
        print(
            ' '.join(
                [
                    f"n={summary['n']}",
                    f"trials={summary['trial_count']}",
                    f"mean_signal_nnz={summary['mean_signal_nnz']}",
                    f"mean_signal_l2_norm={summary['mean_signal_l2_norm']:.6f}",
                    f"mean_support_recall={summary['mean_support_recall']:.6f}",
                    f"mean_normalized_l2_over_tail={summary['mean_normalized_l2_over_tail']:.6f}",
                    f"mean_total_time_seconds={summary['mean_total_time_seconds']:.6f}",
                    f"seed_only_fraction={summary['seed_only_fraction']:.6f}",
                    f"count_sketch_depth_mean={summary['count_sketch_depth_mean']:.6f}",
                ]
            )
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
