#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import math
from dataclasses import asdict, dataclass
from statistics import mean, median
from time import perf_counter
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
from fastcs.study import measurement_breakdown, measurement_count, run_parameter_grid
from fastcs.tail_estimation import normalize_tail_estimation_model

SignalFactory = Callable[[Fischer2025Parameters, np.random.Generator], SparseSignal]


@dataclass(frozen=True)
class ExecutionConfig:
    repetitions: int
    signal_seed: int
    plan_seed: int


@dataclass(frozen=True)
class ProblemConfig:
    n: int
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
    count_sketch_depth: float
    theta_accept: float
    beta_output: float
    alpha_sample: float
    c0: int
    tail_estimation_model: str
    tail_repetitions: int
    decode_max_distance_fraction: float
    enable_code_distance_diagnostics: bool = False


@dataclass(frozen=True)
class SignalConfig:
    signal_family: str
    amplitude_low: float
    amplitude_high: float
    head_amplitude: float
    shoulder_ratio: float
    shoulder_decay: float
    shoulder_multiplier: float
    shoulder_gap: float
    shoulder_jitter: float
    total_support_factor: int
    shoulder_end_ratio: float
    noise_fraction: float
    noise_support_log_factor: float
    target_signal_l2_norm: float


@dataclass(frozen=True)
class ExperimentPreset:
    execution: ExecutionConfig
    problem: ProblemConfig
    algorithm: AlgorithmConfig
    signal: SignalConfig

"""
Parameter reference:

Problem parameters:
- `n`: ambient signal length.
- `k`: shared reference sparsity passed to both the algorithm and the signal family.
  For `exact-sparse-model` it is the exact support size. For the other families it is the target head size and the benchmark reference used in
  `R = ||x - x_hat||_2 / ||x_{-k}||_2`.
- `epsilon`: target recovery-accuracy parameter used to size sketch components and the recovery acceptance threshold.

Algorithm parameters:
- `d_hash`: number of bucket locations each coordinate participates in.
- `coding_scheme`: signature family used for bucket decoding; `structured-balanced` is the compact fast-tier option.
- `alpha_bucket`: bucket-count constant in `bucket_count ~= alpha_bucket * k / epsilon`.
- `alpha_signature`: signature-length constant for the legacy `random-balanced` codebook path.
- `structured_redundancy_factor`: redundancy factor for structured-balanced signatures relative to the information content needed to index `n` coordinates.
- `structured_min_symbol_errors`: target symbol-error tolerance for the structured-balanced decoder.
- `structured_min_inner_distance`: minimum inner-code distance target used by the structured-balanced construction.
- `alpha_count_sketch`: positive Count-Sketch width constant in `count_sketch_width ~= alpha_count_sketch * k / epsilon`.
  Values below `2` are allowed; `2` is a practical default, not a hard minimum.
- `count_sketch_depth`: Count-Sketch depth multiplier for the compact experiment; the actual hash-row depth is `ceil(count_sketch_depth * log2(n))`.
- `theta_accept`: threshold constant in the acceptance test `value^2 >= theta_accept * (epsilon / k) * tail_total`.
- `beta_output`: cap multiplier for the reported support size `output_cap = ceil(beta_output * k)`.
- `alpha_sample`: sampling-rate constant for the tail estimator, `p = min(1, 1 / (alpha_sample * k))`.
- `c0`: block-budget constant for the tail estimator hit-probability schedule.
- `tail_estimation_model`: calibration mode for the tail estimator; `legacy` is accepted as an alias for `default`.
- `tail_repetitions`: number of independent tail-estimator repetitions.
- `decode_max_distance_fraction`: maximum relative decoding distance accepted by the codeword decoder.
- `enable_code_distance_diagnostics`: optionally materialize extra codebook diagnostics; disabling it helps preserve the seed-only fast path.

Signal families:
- `exact-sparse-model`: exactly `k` nonzero coordinates with magnitudes in `[amplitude_low, amplitude_high]`.
- `compressible-two-block-model`: `k` heavy hitters plus a `k`-term geometric shoulder with first shoulder magnitude `shoulder_ratio * head_amplitude` and per-step decay `shoulder_decay`.
- `compressible-two-block-gaussian-cloud-model`: the same two-block base signal plus an additive sparse Gaussian cloud.
  The cloud support size is `ceil(noise_support_log_factor * k * log2 n)` and its expected pre-normalization `L2` norm is `noise_fraction * ||x_{-k}||_2`.
- `underestimated-k-model`: `k` heavy hitters plus a longer geometric shoulder on `(total_support_factor - 1) * k` coordinates.
  The first shoulder magnitude is `shoulder_ratio * head_amplitude`, the last is `shoulder_end_ratio * head_amplitude`, and the intermediate decay is derived from those endpoints and the shoulder length.
- `underestimated-k-flat-model`: `k` heavy hitters plus a flat longer shoulder on `(total_support_factor - 1) * k` coordinates, all at magnitude `shoulder_ratio * head_amplitude`.
- `crowded-shoulder-model`: `k` heavy hitters plus a crowded shoulder of nearby amplitudes just below the head amplitudes.
  `shoulder_multiplier` controls how many shoulder coordinates are added; `shoulder_gap` and `shoulder_jitter` control how close they sit to the head.
- `multiscale-block-model`: `k` heavy hitters plus additional blocks of size `k`, with block amplitudes decaying from `shoulder_ratio * head_amplitude` down to `shoulder_end_ratio * head_amplitude`.

Signal-family parameters:
- `signal_family`: selects which subset of the signal parameters is actually used.
  Signal parameters that do not apply to the selected family are parsed but ignored. The family choice determines the support pattern and amplitude profile before the final `L2` normalization step.
- `amplitude_low`, `amplitude_high`: used only by `exact-sparse-model`.
  Each of the `k` nonzero entries gets a random sign and a magnitude sampled uniformly from `[amplitude_low, amplitude_high]` before global normalization.
- `head_amplitude`: used by all non-exact compact families.
  Sets the baseline magnitude scale of the `k` head coordinates before normalization; all shoulder amplitudes are defined relative to this level.
- `shoulder_ratio`: used by `compressible-two-block-model`, `compressible-two-block-gaussian-cloud-model`, `underestimated-k-model`, `underestimated-k-flat-model`, and `multiscale-block-model`.
  Sets the initial shoulder-to-head amplitude ratio. Larger values make the tail closer in magnitude to the head and therefore harder to separate.
- `shoulder_decay`: used only by `compressible-two-block-model` and `compressible-two-block-gaussian-cloud-model`.
  Geometric decay factor between successive shoulder coordinates. Values closer to `1` make the shoulder flatter and longer-lived; smaller values make it drop off faster.
- `shoulder_multiplier`, `shoulder_gap`, `shoulder_jitter`: used only by `crowded-shoulder-model`.
  `shoulder_multiplier` sets `shoulder_count = ceil(shoulder_multiplier * k)` up to the ambient-dimension cap. `shoulder_gap` sets how far below `head_amplitude` the shoulder band is centered, and `shoulder_jitter` sets the half-width of that band.
- `total_support_factor`: used by `underestimated-k-model`, `underestimated-k-flat-model`, and `multiscale-block-model`.
  Sets the total nonzero support size to `total_support_factor * k`, so the shoulder contributes `(total_support_factor - 1) * k` extra coordinates. In the multiscale model it also sets how many `k`-sized amplitude blocks are present in total.
- `shoulder_end_ratio`: used by `underestimated-k-model` and `multiscale-block-model`.
  Sets the final shoulder-to-head amplitude ratio at the end of the longer shoulder or the last extra block. Together with `shoulder_ratio` and the shoulder length, it determines the implied decay profile.
  In `underestimated-k-model`, the decay is derived from `shoulder_ratio`, `shoulder_end_ratio`, and the shoulder length rather than from `shoulder_decay`.
- `noise_fraction`, `noise_support_log_factor`: used only by `compressible-two-block-gaussian-cloud-model`.
  `noise_support_log_factor` sets the cloud support size `ceil(noise_support_log_factor * k * log2 n)`. `noise_fraction` sets the expected pre-normalization `L2` norm of that cloud relative to the best-`k` tail norm of the underlying two-block signal, so increasing it makes the additive cloud stronger.
- `target_signal_l2_norm`: after the sparse signal is sampled, rescale all nonzero entries by a single factor so the final `||x||_2` matches this value without dense length-`n` materialization.
  This preserves the support pattern and relative amplitude profile while changing the overall signal scale seen by the sketch.
"""


# Working compact-fast default preset for the current experiment script.
DEFAULT_EXPERIMENT = ExperimentPreset(
    execution=ExecutionConfig(
        repetitions=10,
        signal_seed=44,
        plan_seed=301_000_000,
    ),
    problem=ProblemConfig(
        n=10_000_000,
        k=1000,
        epsilon=1,
    ),
    algorithm=AlgorithmConfig(
        d_hash=3,
        coding_scheme='structured-balanced',
        alpha_bucket=3, # robust default 3, may work well up to 1.35
        alpha_signature=1,
        structured_redundancy_factor=1.1,#1.4,
        structured_min_symbol_errors=1,
        structured_min_inner_distance=2,#4,
        alpha_count_sketch=3, # robust default 3, works up to 2
        count_sketch_depth=1,
        theta_accept=1.5,
        beta_output=3.0,
        alpha_sample=8.0,
        c0=128,
        tail_estimation_model='default',
        tail_repetitions=6,
        decode_max_distance_fraction=0.15,
        enable_code_distance_diagnostics=False,
    ),
    signal=SignalConfig(
        signal_family='compressible-two-block-gaussian-cloud-model',
        amplitude_low=3.0,
        amplitude_high=5.0,
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.96,
        shoulder_multiplier=2.0,
        shoulder_gap=0.6,
        shoulder_jitter=0.15,
        total_support_factor=5,
        shoulder_end_ratio=0.01,
        noise_fraction=0.9,
        noise_support_log_factor=1,
        target_signal_l2_norm=1.0,
    ),
)


def parser_defaults_from_preset(preset: ExperimentPreset) -> dict[str, int | float | str | bool]:
    return {
        **asdict(preset.execution),
        **asdict(preset.problem),
        **asdict(preset.algorithm),
        **asdict(preset.signal),
    }


def parse_int_expression(text: str) -> int:
    def evaluate(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Pow):
                return left ** right
            if isinstance(node.op, ast.LShift):
                return left << right
            if isinstance(node.op, ast.RShift):
                return left >> right
        raise argparse.ArgumentTypeError(f'invalid integer expression: {text!r}')

    try:
        expression = ast.parse(text, mode='eval')
    except SyntaxError as exc:
        raise argparse.ArgumentTypeError(f'invalid integer expression: {text!r}') from exc

    value = evaluate(expression)
    if not isinstance(value, int):
        raise argparse.ArgumentTypeError(f'invalid integer expression: {text!r}')
    return value


def build_argument_parser() -> argparse.ArgumentParser:
    defaults = parser_defaults_from_preset(DEFAULT_EXPERIMENT)
    parser = argparse.ArgumentParser(
        description=(
            'Run one compact sparse-signal Fischer2025 experiment and print aggregate metrics. '
            'Signal arguments that do not apply to the selected family are accepted but ignored.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    execution_group = parser.add_argument_group('execution')
    execution_group.add_argument('--repetitions', type=parse_int_expression, default=defaults['repetitions'])
    execution_group.add_argument('--signal-seed', type=parse_int_expression, default=defaults['signal_seed'])
    execution_group.add_argument('--plan-seed', type=parse_int_expression, default=defaults['plan_seed'])

    problem_group = parser.add_argument_group('problem')
    problem_group.add_argument('--n', type=parse_int_expression, default=defaults['n'])
    problem_group.add_argument(
        '--k',
        type=parse_int_expression,
        default=defaults['k'],
        help='Shared reference sparsity passed to both the algorithm and the signal family.',
    )
    problem_group.add_argument('--epsilon', type=float, default=defaults['epsilon'])

    algorithm_group = parser.add_argument_group('algorithm')
    algorithm_group.add_argument('--d-hash', type=parse_int_expression, default=defaults['d_hash'])
    algorithm_group.add_argument('--coding-scheme', choices=['random-balanced', 'structured-balanced'], default=str(defaults['coding_scheme']))
    algorithm_group.add_argument('--alpha-bucket', type=float, default=defaults['alpha_bucket'])
    algorithm_group.add_argument('--alpha-signature', type=float, default=defaults['alpha_signature'])
    algorithm_group.add_argument('--structured-redundancy-factor', type=float, default=defaults['structured_redundancy_factor'])
    algorithm_group.add_argument('--structured-min-symbol-errors', type=parse_int_expression, default=defaults['structured_min_symbol_errors'])
    algorithm_group.add_argument('--structured-min-inner-distance', type=parse_int_expression, default=defaults['structured_min_inner_distance'])
    algorithm_group.add_argument('--alpha-count-sketch', type=float, default=defaults['alpha_count_sketch'], help='positive Count-Sketch width constant; values below 2 are allowed, so 2 is a default rather than a hard minimum')
    algorithm_group.add_argument(
        '--count-sketch-depth',
        type=float,
        default=defaults['count_sketch_depth'],
        help='Count-Sketch depth multiplier; actual depth is ceil(count_sketch_depth * log2(n)). Use 1 for one logarithmic depth schedule.',
    )
    algorithm_group.add_argument('--theta-accept', type=float, default=defaults['theta_accept'])
    algorithm_group.add_argument('--beta-output', type=float, default=defaults['beta_output'])
    algorithm_group.add_argument('--alpha-sample', type=float, default=defaults['alpha_sample'])
    algorithm_group.add_argument('--c0', type=parse_int_expression, default=defaults['c0'])
    algorithm_group.add_argument(
        '--tail-estimation-model',
        type=normalize_tail_estimation_model,
        metavar='{default,alpha-calibrated,alpha-hit-calibrated}',
        default=str(defaults['tail_estimation_model']),
        help="tail-estimator calibration mode; 'legacy' is accepted as an alias for 'default'",
    )
    algorithm_group.add_argument('--tail-repetitions', type=parse_int_expression, default=defaults['tail_repetitions'])
    algorithm_group.add_argument('--decode-max-distance-fraction', type=float, default=defaults['decode_max_distance_fraction'])
    algorithm_group.add_argument(
        '--enable-code-distance-diagnostics',
        action='store_true',
        default=bool(defaults['enable_code_distance_diagnostics']),
    )

    signal_group = parser.add_argument_group('signal')
    signal_group.add_argument(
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
        default=str(defaults['signal_family']),
        help='selects the compact signal family; non-applicable signal knobs are ignored and the family determines the support and amplitude profile before final normalization',
    )
    signal_group.add_argument(
        '--amplitude-low',
        type=float,
        default=defaults['amplitude_low'],
        help='exact-sparse-model only: lower end of the uniform magnitude range for the k nonzero entries before normalization',
    )
    signal_group.add_argument(
        '--amplitude-high',
        type=float,
        default=defaults['amplitude_high'],
        help='exact-sparse-model only: upper end of the uniform magnitude range for the k nonzero entries before normalization',
    )
    signal_group.add_argument(
        '--head-amplitude',
        type=float,
        default=defaults['head_amplitude'],
        help='all non-exact families: baseline head magnitude scale before normalization; shoulder amplitudes are defined relative to it',
    )
    signal_group.add_argument(
        '--shoulder-ratio',
        type=float,
        default=defaults['shoulder_ratio'],
        help='two-block, underestimated-k, underestimated-k-flat, and multiscale families: initial shoulder or extra-block amplitude as a fraction of head_amplitude',
    )
    signal_group.add_argument(
        '--shoulder-decay',
        type=float,
        default=defaults['shoulder_decay'],
        help='compressible-two-block families only: geometric decay factor between successive shoulder coordinates',
    )
    signal_group.add_argument(
        '--shoulder-multiplier',
        type=float,
        default=defaults['shoulder_multiplier'],
        help='crowded-shoulder-model only: sets shoulder_count = ceil(shoulder_multiplier * k), capped by n - k',
    )
    signal_group.add_argument(
        '--shoulder-gap',
        type=float,
        default=defaults['shoulder_gap'],
        help='crowded-shoulder-model only: centers the shoulder amplitude band this far below head_amplitude',
    )
    signal_group.add_argument(
        '--shoulder-jitter',
        type=float,
        default=defaults['shoulder_jitter'],
        help='crowded-shoulder-model only: half-width of the shoulder amplitude band around head_amplitude - shoulder_gap',
    )
    signal_group.add_argument(
        '--total-support-factor',
        type=parse_int_expression,
        default=defaults['total_support_factor'],
        help='underestimated-k, underestimated-k-flat, and multiscale families: total support multiplier so nnz = total_support_factor * k',
    )
    signal_group.add_argument(
        '--shoulder-end-ratio',
        type=float,
        default=defaults['shoulder_end_ratio'],
        help='underestimated-k and multiscale families: final shoulder or last-block amplitude as a fraction of head_amplitude',
    )
    signal_group.add_argument(
        '--noise-fraction',
        type=float,
        default=defaults['noise_fraction'],
        help='compressible-two-block-gaussian-cloud-model only: expected pre-normalization cloud L2 norm as a fraction of the base signal tail norm',
    )
    signal_group.add_argument(
        '--noise-support-log-factor',
        type=float,
        default=defaults['noise_support_log_factor'],
        help='compressible-two-block-gaussian-cloud-model only: cloud support-size constant in ceil(noise_support_log_factor * k * log2 n)',
    )
    signal_group.add_argument(
        '--target-signal-l2-norm',
        type=float,
        default=defaults['target_signal_l2_norm'],
        help='rescale the sampled sparse signal to this final L2 norm while preserving support and relative amplitudes',
    )
    return parser


def scheduled_count_sketch_depth(multiplier: float, n: int) -> int:
    if multiplier <= 0.0:
        raise ValueError('count_sketch_depth multiplier must be positive')
    return max(1, int(math.ceil(multiplier * math.log2(max(n, 2)))))


def build_fischer_params(args: argparse.Namespace) -> Fischer2025Parameters:
    actual_count_sketch_depth = scheduled_count_sketch_depth(float(args.count_sketch_depth), int(args.n))
    return Fischer2025Parameters(
        n=args.n,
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
        count_sketch_depth=actual_count_sketch_depth,
        theta_accept=args.theta_accept,
        beta_output=args.beta_output,
        alpha_sample=args.alpha_sample,
        c0=args.c0,
        tail_estimation_model=args.tail_estimation_model,
        tail_repetitions=args.tail_repetitions,
        decode_max_distance_fraction=args.decode_max_distance_fraction,
        compute_code_distance_diagnostics=args.enable_code_distance_diagnostics,
    )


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


def c_constant(params: Fischer2025Parameters) -> float:
    return float(measurement_count(params) / (params.k * math.log2(max(params.n, 2))))


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    return float(np.quantile(np.asarray(values, dtype=float), q))


def mean_value(rows: list[dict[str, float | int | bool | str]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows))


def mean_bool(rows: list[dict[str, float | int | bool | str]], key: str) -> float:
    return float(mean(float(bool(row[key])) for row in rows))


def format_value(value: object) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return 'nan'
        if math.isinf(value):
            return 'inf' if value > 0 else '-inf'
        return f'{value:.6f}'
    return str(value)


def print_section(title: str, values: dict[str, object]) -> None:
    print(f'[{title}]')
    for key, value in values.items():
        print(f'{key}: {format_value(value)}')
    print()


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.repetitions < 1:
        raise ValueError('repetitions must be positive')

    params = build_fischer_params(args)
    validate_compact_fast_params(params)
    signal_factory = build_signal_factory(args)
    signal_seeds = list(range(args.signal_seed, args.signal_seed + args.repetitions))

    experiment_start = perf_counter()
    rows = run_parameter_grid(
        [params],
        signal_factory,
        signal_seeds=signal_seeds,
        base_plan_seed=args.plan_seed,
        include_timing=True,
        execution_tier=COMPACT_FAST_EXECUTION_TIER,
    )
    experiment_wall_clock_seconds = perf_counter() - experiment_start

    ratios = [float(row['normalized_l2_over_tail']) for row in rows]
    absolute_errors = [float(row['error_norm']) for row in rows]
    first_row = rows[0]
    measurements = measurement_breakdown(params)
    signal_nnz_values = [int(row['signal_nnz']) for row in rows]

    if params.coding_scheme != 'structured-balanced':
        print('warning: random-balanced coding is still the legacy/reference path and is not polylogarithmic in n.')
        print()
    if not bool(first_row['seed_only_plan']):
        print('warning: this setup materialized part of the plan; disable diagnostics or use structured-balanced to stay on the seed-only path.')
        print()

    setup_section = {
        'execution_tier': COMPACT_FAST_EXECUTION_TIER,
        'count_sketch_depth_multiplier': float(args.count_sketch_depth),
        'runtime_contract': compact_fast_runtime_contract(),
        'repetitions': len(rows),
        'signal_seed_start': args.signal_seed,
        'signal_seed_end': signal_seeds[-1],
        'plan_seed_start': args.plan_seed,
        'plan_seed_end': args.plan_seed + len(rows) - 1,
        **params.as_dict(),
    }
    signal_section = {
        **signal_parameter_summary(args),
        'signal_representation': first_row['signal_representation'],
        'mean_signal_l2_norm': mean_value(rows, 'signal_l2_norm'),
        'min_signal_l2_norm': min(float(row['signal_l2_norm']) for row in rows),
        'max_signal_l2_norm': max(float(row['signal_l2_norm']) for row in rows),
        'mean_signal_nnz': int(round(mean(signal_nnz_values))),
        'min_signal_nnz': min(signal_nnz_values),
        'max_signal_nnz': max(signal_nnz_values),
    }
    measurement_section = {
        'bucket_count': params.bucket_count,
        'signature_length': params.signature_length,
        'count_sketch_width': params.count_sketch_width,
        'count_sketch_depth_multiplier': float(args.count_sketch_depth),
        'count_sketch_depth': params.count_sketch_depth,
        'output_cap': params.output_cap,
        **measurements,
        'c_constant': c_constant(params),
    }
    recovery_section = {
        'trial_count': len(rows),
        'absolute_l2_error_mean': float(mean(absolute_errors)),
        'absolute_l2_error_median': float(median(absolute_errors)),
        'absolute_l2_error_p90': quantile(absolute_errors, 0.9),
        'absolute_l2_error_p95': quantile(absolute_errors, 0.95),
        'absolute_l2_error_max': max(absolute_errors),
        'top_k_value_relative_l2_error_mean': mean_value(rows, 'top_k_value_relative_l2_error'),
        'top_k_value_relative_l2_error_p90': quantile([float(row['top_k_value_relative_l2_error']) for row in rows], 0.9),
        'r_mean': float(mean(ratios)),
        'r_median': float(median(ratios)),
        'r_p90': quantile(ratios, 0.9),
        'r_p95': quantile(ratios, 0.95),
        'r_max': max(ratios),
        'success_rate_r_le_2': float(mean(float(ratio <= 2.0) for ratio in ratios)),
        'support_recall_mean': mean_value(rows, 'support_recall'),
        'support_precision_mean': mean_value(rows, 'support_precision'),
        'support_f1_mean': mean_value(rows, 'support_f1'),
        'exact_recovery_rate': mean_bool(rows, 'exact_recovery'),
        'exact_support_recovery_rate': mean_bool(rows, 'exact_support_recovery'),
    }
    decoder_section = {
        'seed_only_plan': bool(first_row['seed_only_plan']),
        'tail_estimation_model': str(first_row['tail_estimation_model']),
        'count_sketch_materialized': bool(first_row['count_sketch_materialized']),
        'tail_estimator_materialized': bool(first_row['tail_estimator_materialized']),
        'codewords_materialized': bool(first_row['codewords_materialized']),
        'candidate_fraction_mean': mean_value(rows, 'candidate_fraction'),
        'query_fraction_mean': mean_value(rows, 'query_fraction'),
        'bucket_pop_factor_mean': mean_value(rows, 'bucket_pop_factor'),
        'decoder_work_mean': mean_value(rows, 'decoder_work'),
        'bucket_pops_mean': mean_value(rows, 'bucket_pops'),
        'count_sketch_queries_mean': mean_value(rows, 'count_sketch_queries'),
        'max_queue_size_mean': mean_value(rows, 'max_queue_size'),
    }
    timing_section = {
        'measure_time_seconds_mean': mean_value(rows, 'measure_time_seconds'),
        'recover_time_seconds_mean': mean_value(rows, 'recover_time_seconds'),
        'total_time_seconds_mean': mean_value(rows, 'total_time_seconds'),
        'experiment_wall_clock_seconds': experiment_wall_clock_seconds,
        'wall_clock_seconds_per_trial': experiment_wall_clock_seconds / len(rows),
    }

    print_section('setup', setup_section)
    print_section('signal', signal_section)
    print_section('measurements', measurement_section)
    print_section('recovery', recovery_section)
    print_section('decoder', decoder_section)
    print_section('timing', timing_section)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
