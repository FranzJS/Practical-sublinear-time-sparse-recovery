#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from fastcs.coding import balanced_codeword_capacity
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.study import measurement_count
from run_fischer2025_benchmark import (
    BenchmarkConfig,
    PROFILE_OVERRIDES,
    build_benchmark_family,
    config_identifier,
    parse_int_csv,
    plot_scaleup_quality,
    plot_search_quality,
    plot_search_tradeoff,
    run_suite,
    select_configs,
    summarize_rows,
    write_csv,
)


# Warning: this script layers on top of the dense legacy benchmark path.
# It is useful for continuity, but not for fast-tier sparse-runtime validation.


def parse_float_csv(text: str) -> list[float]:
    return [float(piece.strip()) for piece in text.split(',') if piece.strip()]


def parse_profile_csv(text: str) -> list[str]:
    return [piece.strip() for piece in text.split(',') if piece.strip()]


def build_focus_configs(
    *,
    n: int,
    k: int,
    epsilon: float,
    alpha_buckets: list[float],
    alpha_signatures: list[float],
    alpha_count_sketches: list[float],
    count_sketch_depths: list[int],
    profile_names: list[str],
) -> list[BenchmarkConfig]:
    base = Fischer2025Parameters(
        n=n,
        k=k,
        epsilon=epsilon,
        d_hash=3,
        alpha_bucket=2.0,
        alpha_signature=2.0,
        alpha_count_sketch=2.0,
        count_sketch_depth=7,
        theta_accept=3.0,
        beta_output=3.0,
        alpha_sample=4.0,
        c0=128,
        tail_repetitions=7,
        decode_max_distance_fraction=0.10,
        compute_code_distance_diagnostics=False,
    )
    profile_map = {str(profile['benchmark_profile']): profile for profile in PROFILE_OVERRIDES}
    configs: list[BenchmarkConfig] = []
    for profile_name in profile_names:
        if profile_name not in profile_map:
            raise ValueError(f'unknown profile {profile_name!r}')
        profile = profile_map[profile_name]
        overrides = {key: value for key, value in profile.items() if key != 'benchmark_profile'}
        for alpha_bucket in alpha_buckets:
            for alpha_signature in alpha_signatures:
                for alpha_count_sketch in alpha_count_sketches:
                    for depth in count_sketch_depths:
                        params = replace(
                            base,
                            alpha_bucket=float(alpha_bucket),
                            alpha_signature=float(alpha_signature),
                            alpha_count_sketch=float(alpha_count_sketch),
                            count_sketch_depth=int(depth),
                            **overrides,
                        )
                        if balanced_codeword_capacity(params.signature_length) < params.n:
                            continue
                        configs.append(
                            BenchmarkConfig(
                                config_id=config_identifier(profile_name, params),
                                benchmark_profile=profile_name,
                                params=params,
                            )
                        )
    configs.sort(key=lambda config: (measurement_count(config.params), config.config_id))
    return configs


def lift_to_large(summary: dict[str, float | int | str], *, n: int, k: int) -> BenchmarkConfig:
    params = Fischer2025Parameters(
        n=n,
        k=k,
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
    return BenchmarkConfig(
        config_id=str(summary['config_id']),
        benchmark_profile=str(summary['benchmark_profile']),
        params=params,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='Run a focused multiscale Fischer2025 benchmark toward large-n validation.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--search-ns', default='1024,2048,4096')
    parser.add_argument('--large-n', type=int, default=100_000)
    parser.add_argument('--k', type=int, default=40)
    parser.add_argument('--epsilon', type=float, default=1.0)
    parser.add_argument('--search-signal-seeds', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--search-sketch-seeds', default='101,102,103,104,105,106,107,108')
    parser.add_argument('--validate-signal-seeds', default='21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40')
    parser.add_argument('--validate-sketch-seeds', default='201,202,203,204,205,206,207,208')
    parser.add_argument('--top-configs', type=int, default=12)
    parser.add_argument('--success-threshold', type=float, default=0.9)
    parser.add_argument('--alpha-buckets', default='2.0,3.0')
    parser.add_argument('--alpha-signatures', default='2.0,2.5,3.0,4.0')
    parser.add_argument('--alpha-count-sketches', default='1.5,2.0')
    parser.add_argument('--count-sketch-depths', default='5,7')
    parser.add_argument('--profiles', default='strict-threshold,balanced-threshold,permissive-threshold')
    parser.add_argument('--stop-on-first-success', action='store_true')
    parser.add_argument('--head-amplitude', type=float, default=1.0)
    parser.add_argument('--shoulder-ratio', type=float, default=0.8)
    parser.add_argument('--shoulder-decay', type=float, default=0.92)
    parser.add_argument('--noise-fraction', type=float, default=0.15)
    args = parser.parse_args()

    output_dir = args.output_dir
    data_dir = output_dir / 'data'
    figures_dir = output_dir / 'figures'
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    search_ns = parse_int_csv(args.search_ns)
    search_signal_seeds = parse_int_csv(args.search_signal_seeds)
    search_sketch_seeds = parse_int_csv(args.search_sketch_seeds)
    validate_signal_seeds = parse_int_csv(args.validate_signal_seeds)
    validate_sketch_seeds = parse_int_csv(args.validate_sketch_seeds)
    alpha_buckets = parse_float_csv(args.alpha_buckets)
    alpha_signatures = parse_float_csv(args.alpha_signatures)
    alpha_count_sketches = parse_float_csv(args.alpha_count_sketches)
    count_sketch_depths = parse_int_csv(args.count_sketch_depths)
    profile_names = parse_profile_csv(args.profiles)

    family = build_benchmark_family(
        head_amplitude=args.head_amplitude,
        shoulder_ratio=args.shoulder_ratio,
        shoulder_decay=args.shoulder_decay,
        noise_fraction=args.noise_fraction,
    )

    stages: list[dict[str, object]] = []
    all_large_summaries: list[dict[str, float | int | str]] = []
    best_scalable: dict[str, object] | None = None

    for search_n in search_ns:
        print(f'=== search stage n={search_n}, validate at n={args.large_n} ===', flush=True)
        configs = build_focus_configs(
            n=search_n,
            k=args.k,
            epsilon=args.epsilon,
            alpha_buckets=alpha_buckets,
            alpha_signatures=alpha_signatures,
            alpha_count_sketches=alpha_count_sketches,
            count_sketch_depths=count_sketch_depths,
            profile_names=profile_names,
        )
        print(f'config_count={len(configs)}', flush=True)
        search_rows = run_suite(
            configs,
            family,
            search_signal_seeds,
            sketch_seeds=search_sketch_seeds,
            include_timing=True,
        )
        search_summaries, search_sketch_summaries = summarize_rows(search_rows)
        selected_summaries, selection_metadata = select_configs(
            search_summaries,
            top_configs=args.top_configs,
            success_threshold=args.success_threshold,
        )
        selected_ids = [str(summary['config_id']) for summary in selected_summaries]
        print('selected configs:', flush=True)
        for summary in selected_summaries:
            print(
                '  ',
                summary['config_id'],
                'C=', f"{float(summary['c_constant']):.3f}",
                'success=', f"{float(summary['success_rate']):.3f}",
                'median_R=', f"{float(summary['r_median']):.3f}",
                'p90_R=', f"{float(summary['r_p90']):.3f}",
                flush=True,
            )

        large_configs = [lift_to_large(summary, n=args.large_n, k=args.k) for summary in selected_summaries]
        large_rows = run_suite(
            large_configs,
            family,
            validate_signal_seeds,
            sketch_seeds=validate_sketch_seeds,
            include_timing=True,
        )
        large_summaries, large_sketch_summaries = summarize_rows(large_rows)
        all_large_summaries.extend(large_summaries)
        print('large-n validation:', flush=True)
        for summary in large_summaries:
            print(
                '  ',
                summary['config_id'],
                'C=', f"{float(summary['c_constant']):.3f}",
                'success=', f"{float(summary['success_rate']):.3f}",
                'median_R=', f"{float(summary['r_median']):.3f}",
                'p90_R=', f"{float(summary['r_p90']):.3f}",
                flush=True,
            )

        stage_prefix = f'fischer2025-compressible-focus-{search_n}-to-{args.large_n}'
        write_csv(data_dir / f'{stage_prefix}-search-trials.csv', search_rows)
        write_csv(data_dir / f'{stage_prefix}-search-summary.csv', search_summaries)
        write_csv(data_dir / f'{stage_prefix}-search-sketch-summary.csv', search_sketch_summaries)
        write_csv(data_dir / f'{stage_prefix}-large-trials.csv', large_rows)
        write_csv(data_dir / f'{stage_prefix}-large-summary.csv', large_summaries)
        write_csv(data_dir / f'{stage_prefix}-large-sketch-summary.csv', large_sketch_summaries)
        plot_search_tradeoff(search_summaries, set(selected_ids), figures_dir / f'{stage_prefix}-c-vs-success.png')
        plot_search_quality(search_summaries, set(selected_ids), figures_dir / f'{stage_prefix}-c-vs-rp90.png')
        plot_scaleup_quality(large_summaries, [str(summary['config_id']) for summary in large_summaries], figures_dir / f'{stage_prefix}-large-scale.png')

        feasible_large = [summary for summary in large_summaries if float(summary['success_rate']) >= args.success_threshold]
        feasible_large.sort(
            key=lambda summary: (
                float(summary['c_constant']),
                float(summary['r_p90']),
                float(summary['r_median']),
                str(summary['config_id']),
            )
        )
        stage_record = {
            'search_n': search_n,
            'selection': selection_metadata,
            'selected_configs': selected_summaries,
            'large_summaries': large_summaries,
            'scalable_configs': feasible_large,
        }
        stages.append(stage_record)
        if feasible_large:
            best_scalable = {'search_n': search_n, 'summary': feasible_large[0]}
            print(
                'best scalable config:',
                feasible_large[0]['config_id'],
                f"C={float(feasible_large[0]['c_constant']):.3f}",
                f"success={float(feasible_large[0]['success_rate']):.3f}",
                flush=True,
            )
            if args.stop_on_first_success:
                break
        else:
            print(f'no config met success >= {args.success_threshold:.2f} at n={args.large_n}', flush=True)

    overall_scalable = [summary for summary in all_large_summaries if float(summary['success_rate']) >= args.success_threshold]
    overall_scalable.sort(
        key=lambda summary: (
            float(summary['c_constant']),
            float(summary['r_p90']),
            float(summary['r_median']),
            str(summary['config_id']),
        )
    )
    summary_payload = {
        'search_ns': search_ns,
        'large_n': args.large_n,
        'k': args.k,
        'epsilon': args.epsilon,
        'success_threshold': args.success_threshold,
        'top_configs': args.top_configs,
        'search_signal_seeds': search_signal_seeds,
        'search_sketch_seeds': search_sketch_seeds,
        'validate_signal_seeds': validate_signal_seeds,
        'validate_sketch_seeds': validate_sketch_seeds,
        'focus_grid': {
            'alpha_buckets': alpha_buckets,
            'alpha_signatures': alpha_signatures,
            'alpha_count_sketches': alpha_count_sketches,
            'count_sketch_depths': count_sketch_depths,
            'profiles': profile_names,
        },
        'family': family.metadata | {'name': family.name},
        'stages': stages,
        'best_scalable': best_scalable,
        'overall_scalable_configs': overall_scalable,
    }
    (data_dir / 'fischer2025-compressible-focus-summary.json').write_text(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(f'wrote focused multiscale artifacts to {output_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
