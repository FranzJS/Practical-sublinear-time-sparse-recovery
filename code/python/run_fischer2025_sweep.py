#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import (
    gaussian_tail_std_for_separation,
    generate_compressible_two_block_signal_model,
    generate_crowded_shoulder_signal,
    generate_exact_sparse_signal,
    generate_exact_sparse_signal_model,
    generate_power_law_signal,
    generate_sparse_plus_gaussian_tail_signal,
    generate_sparse_plus_laplace_tail_signal,
    generate_sparse_plus_student_t_tail_signal,
    generate_underestimated_k_signal_model,
    laplace_tail_scale_for_separation,
    student_t_tail_scale_for_separation,
)
from fastcs.study import expand_parameter_grid, run_parameter_grid

_GAUSSIAN_FAMILIES = {'sparse-plus-tail', 'sparse-plus-gaussian-tail'}


def parse_scalar(text: str) -> int | float | bool | str:
    lowered = text.lower()
    if lowered == 'true':
        return True
    if lowered == 'false':
        return False
    try:
        if any(char in text for char in '.eE'):
            return float(text)
        return int(text)
    except ValueError:
        return text


def parse_int_csv(text: str) -> list[int]:
    return [int(piece.strip()) for piece in text.split(',') if piece.strip()]


def parse_grid(entries: list[str]) -> dict[str, list[int | float | bool]]:
    grid: dict[str, list[int | float | bool]] = {}
    valid_fields = set(Fischer2025Parameters.__dataclass_fields__)
    for entry in entries:
        if '=' not in entry:
            raise ValueError(f'invalid --grid entry {entry!r}; expected name=v1,v2,...')
        name, raw_values = entry.split('=', 1)
        name = name.strip()
        if name not in valid_fields:
            raise ValueError(f'unknown Fischer2025 parameter {name!r}')
        values = [parse_scalar(piece.strip()) for piece in raw_values.split(',') if piece.strip()]
        if not values:
            raise ValueError(f'grid entry {entry!r} has no values')
        grid[name] = values
    return grid


def build_signal_factory(args: argparse.Namespace):
    if args.signal_family == 'exact-sparse':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            return generate_exact_sparse_signal(
                params.n,
                params.k,
                rng,
                amplitude_low=args.amplitude_low,
                amplitude_high=args.amplitude_high,
            )
        return factory

    if args.signal_family == 'exact-sparse-model':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator):
            return generate_exact_sparse_signal_model(
                params.n,
                params.k,
                rng,
                amplitude_low=args.amplitude_low,
                amplitude_high=args.amplitude_high,
            )
        return factory

    if args.signal_family == 'compressible-two-block-model':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator):
            return generate_compressible_two_block_signal_model(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_decay=args.shoulder_decay,
            )
        return factory

    if args.signal_family == 'underestimated-k-model':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator):
            return generate_underestimated_k_signal_model(
                params.n,
                params.k,
                rng,
                total_support_factor=args.total_support_factor,
                head_amplitude=args.head_amplitude,
                shoulder_ratio=args.shoulder_ratio,
                shoulder_end_ratio=args.shoulder_end_ratio,
            )
        return factory

    if args.signal_family in _GAUSSIAN_FAMILIES:
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            tail_std = args.tail_std
            if args.target_separation is not None:
                tail_std = gaussian_tail_std_for_separation(
                    params.n,
                    params.k,
                    head_amplitude=args.head_amplitude,
                    separation=args.target_separation,
                )
            return generate_sparse_plus_gaussian_tail_signal(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                tail_std=tail_std,
            )
        return factory

    if args.signal_family == 'sparse-plus-laplace-tail':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            tail_scale = args.tail_scale
            if args.target_separation is not None:
                tail_scale = laplace_tail_scale_for_separation(
                    params.n,
                    params.k,
                    head_amplitude=args.head_amplitude,
                    separation=args.target_separation,
                )
            return generate_sparse_plus_laplace_tail_signal(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                tail_scale=tail_scale,
            )
        return factory

    if args.signal_family == 'sparse-plus-student-t-tail':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            tail_scale = args.tail_scale
            if args.target_separation is not None:
                tail_scale = student_t_tail_scale_for_separation(
                    params.n,
                    params.k,
                    head_amplitude=args.head_amplitude,
                    separation=args.target_separation,
                    degrees_of_freedom=args.student_t_df,
                )
            return generate_sparse_plus_student_t_tail_signal(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                tail_scale=tail_scale,
                degrees_of_freedom=args.student_t_df,
            )
        return factory

    if args.signal_family == 'crowded-shoulder':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            return generate_crowded_shoulder_signal(
                params.n,
                params.k,
                rng,
                head_amplitude=args.head_amplitude,
                shoulder_multiplier=args.shoulder_multiplier,
                shoulder_gap=args.shoulder_gap,
                shoulder_jitter=args.shoulder_jitter,
                background_std=args.background_std,
            )
        return factory

    if args.signal_family == 'power-law':
        def factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
            del rng
            return generate_power_law_signal(
                params.n,
                alpha=args.power_alpha,
                scale=args.power_scale,
                alternating_signs=not args.nonnegative_power_law,
            )
        return factory

    raise ValueError(f'unsupported signal family {args.signal_family!r}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Run a reproducible Fischer2025 hyperparameter sweep.')
    parser.add_argument('--output', type=Path, required=True, help='CSV output path')
    parser.add_argument(
        '--signal-family',
        choices=[
            'exact-sparse',
            'exact-sparse-model',
            'compressible-two-block-model',
            'sparse-plus-tail',
            'sparse-plus-gaussian-tail',
            'sparse-plus-laplace-tail',
            'sparse-plus-student-t-tail',
            'crowded-shoulder',
            'power-law',
            'underestimated-k-model',
        ],
        default='sparse-plus-tail',
    )
    parser.add_argument('--signal-seeds', default='1,2,3', help='Comma-separated list of integer seeds')
    parser.add_argument('--base-plan-seed', type=int, default=1000)
    parser.add_argument('--grid', action='append', default=[], help='Parameter grid entry like alpha_bucket=8,16,32')

    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--k', type=int, required=True)
    parser.add_argument('--epsilon', type=float, required=True)
    parser.add_argument('--d-hash', type=int, default=3)
    parser.add_argument('--alpha-bucket', type=float, default=16.0)
    parser.add_argument('--alpha-signature', type=float, default=32.0)
    parser.add_argument('--alpha-count-sketch', type=float, default=8.0)
    parser.add_argument('--count-sketch-depth', type=int, default=7)
    parser.add_argument('--theta-accept', type=float, default=0.5)
    parser.add_argument('--beta-output', type=float, default=3.0)
    parser.add_argument('--alpha-sample', type=float, default=64.0)
    parser.add_argument('--c0', type=int, default=128)
    parser.add_argument('--tail-repetitions', type=int, default=9)
    parser.add_argument('--decode-max-distance-fraction', type=float, default=0.25)
    parser.add_argument('--disable-code-distance-diagnostics', action='store_true')

    parser.add_argument('--amplitude-low', type=float, default=3.0)
    parser.add_argument('--amplitude-high', type=float, default=5.0)
    parser.add_argument('--head-amplitude', type=float, default=6.0)
    parser.add_argument('--target-separation', type=float, default=None)
    parser.add_argument('--tail-std', type=float, default=0.03)
    parser.add_argument('--tail-scale', type=float, default=0.03)
    parser.add_argument('--student-t-df', type=float, default=3.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--shoulder-multiplier', type=float, default=2.0)
    parser.add_argument('--shoulder-gap', type=float, default=0.75)
    parser.add_argument('--shoulder-jitter', type=float, default=0.15)
    parser.add_argument('--shoulder-end-ratio', type=float, default=0.25)
    parser.add_argument('--total-support-factor', type=int, default=10)
    parser.add_argument('--background-std', type=float, default=0.0)
    parser.add_argument('--power-alpha', type=float, default=1.2)
    parser.add_argument('--power-scale', type=float, default=1.0)
    parser.add_argument('--nonnegative-power-law', action='store_true')

    args = parser.parse_args()

    base_params = Fischer2025Parameters(
        n=args.n,
        k=args.k,
        epsilon=args.epsilon,
        d_hash=args.d_hash,
        alpha_bucket=args.alpha_bucket,
        alpha_signature=args.alpha_signature,
        alpha_count_sketch=args.alpha_count_sketch,
        count_sketch_depth=args.count_sketch_depth,
        theta_accept=args.theta_accept,
        beta_output=args.beta_output,
        alpha_sample=args.alpha_sample,
        c0=args.c0,
        tail_repetitions=args.tail_repetitions,
        decode_max_distance_fraction=args.decode_max_distance_fraction,
        compute_code_distance_diagnostics=not args.disable_code_distance_diagnostics,
    )

    parameter_sets = expand_parameter_grid(base_params, parse_grid(args.grid))
    signal_factory = build_signal_factory(args)
    rows = run_parameter_grid(
        parameter_sets,
        signal_factory,
        signal_seeds=parse_int_csv(args.signal_seeds),
        base_plan_seed=args.base_plan_seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with args.output.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        mean_recall = mean(float(row['support_recall']) for row in rows)
        mean_error = mean(float(row['normalized_l2_over_tail']) for row in rows)
    else:
        with args.output.open('w', newline='') as handle:
            handle.write('')
        mean_recall = float('nan')
        mean_error = float('nan')

    print(f'wrote {len(rows)} rows to {args.output}')
    print(f'mean_support_recall={mean_recall:.6f}')
    print(f'mean_normalized_l2_over_tail={mean_error:.6f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
