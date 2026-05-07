from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fastcs.coding import balanced_codeword_capacity
from fastcs.compact_fast import COMPACT_FAST_EXECUTION_TIER
from fastcs.fischer2025 import Fischer2025Parameters
from fastcs.signals import (
    SparseSignal,
    add_gaussian_noise_cloud_model,
    gaussian_cloud_support_size,
    gaussian_tail_std_for_separation,
    generate_compressible_two_block_gaussian_cloud_signal_model,
    generate_compressible_two_block_signal,
    generate_compressible_two_block_signal_model,
    generate_crowded_shoulder_signal,
    generate_crowded_shoulder_signal_model,
    generate_exact_sparse_signal,
    generate_exact_sparse_signal_model,
    generate_multiscale_block_signal_model,
    generate_sparse_plus_laplace_tail_signal,
    generate_sparse_plus_student_t_tail_signal,
    generate_underestimated_k_flat_signal_model,
    generate_underestimated_k_signal,
    generate_underestimated_k_signal_model,
    laplace_tail_scale_for_separation,
    student_t_tail_scale_for_separation,
)
from run_fischer2025_compact_signal_experiment import build_argument_parser, build_fischer_params

from fastcs.study import (
    evaluate_recovery,
    expand_parameter_grid,
    measurement_breakdown,
    measurement_count,
    run_parameter_grid,
)


BASE_PARAMS = Fischer2025Parameters(n=48, k=3, epsilon=0.25, alpha_bucket=20, alpha_signature=18, alpha_count_sketch=10, count_sketch_depth=7)


def signal_factory(params: Fischer2025Parameters, rng: np.random.Generator) -> np.ndarray:
    return generate_exact_sparse_signal(params.n, params.k, rng, amplitude_low=2.0, amplitude_high=3.5)


def sparse_signal_factory(params: Fischer2025Parameters, rng: np.random.Generator) -> SparseSignal:
    return generate_exact_sparse_signal_model(params.n, params.k, rng, amplitude_low=2.0, amplitude_high=3.5)


def test_expand_parameter_grid_returns_all_combinations() -> None:
    variants = expand_parameter_grid(BASE_PARAMS, {'alpha_bucket': [8, 16], 'theta_accept': [0.25, 0.5, 0.75]})
    assert len(variants) == 6
    seen = {(variant.alpha_bucket, variant.theta_accept) for variant in variants}
    assert seen == {(8, 0.25), (8, 0.5), (8, 0.75), (16, 0.25), (16, 0.5), (16, 0.75)}


def test_compact_experiment_count_sketch_depth_is_log_multiplier() -> None:
    parser = build_argument_parser()
    args = parser.parse_args(['--n', '1024', '--k', '16', '--count-sketch-depth', '1'])
    params = build_fischer_params(args)
    assert params.count_sketch_depth == 10

    args = parser.parse_args(['--n', '1024', '--k', '16', '--count-sketch-depth', '0.5'])
    params = build_fischer_params(args)
    assert params.count_sketch_depth == 5


def test_measurement_helpers_return_consistent_counts() -> None:
    breakdown = measurement_breakdown(BASE_PARAMS)
    assert breakdown['bucket_measurements'] == BASE_PARAMS.bucket_count * BASE_PARAMS.signature_length
    assert breakdown['count_sketch_measurements'] == BASE_PARAMS.count_sketch_width * BASE_PARAMS.count_sketch_depth
    assert breakdown['tail_measurements'] == BASE_PARAMS.tail_repetitions
    assert breakdown['measurement_count'] == measurement_count(BASE_PARAMS)


def test_run_parameter_grid_is_reproducible() -> None:
    parameter_sets = expand_parameter_grid(BASE_PARAMS, {'alpha_bucket': [12, 18]})
    rows_a = run_parameter_grid(parameter_sets, signal_factory, signal_seeds=[1, 2], base_plan_seed=100)
    rows_b = run_parameter_grid(parameter_sets, signal_factory, signal_seeds=[1, 2], base_plan_seed=100)
    assert rows_a == rows_b
    assert len(rows_a) == 4
    for row in rows_a:
        assert 'support_recall' in row
        assert 'normalized_l2_over_tail' in row
        assert 'accepted_candidates' in row
        assert 'measurement_count' in row
        assert 'recover_time_seconds' in row
        assert 'query_fraction' in row


def test_run_parameter_grid_supports_sparse_signal_models() -> None:
    parameter_sets = expand_parameter_grid(BASE_PARAMS, {'alpha_bucket': [12, 18]})
    rows = run_parameter_grid(parameter_sets, sparse_signal_factory, signal_seeds=[1, 2], base_plan_seed=100)
    assert len(rows) == 4
    for row in rows:
        assert 'support_recall' in row
        assert 'normalized_l2_over_tail' in row
        assert 'measurement_count' in row
        assert row['signal_representation'] == 'sparse'
        assert row['signal_nnz'] == BASE_PARAMS.k
        assert row['count_sketch_materialized'] is False
        assert row['tail_estimator_materialized'] is False
        assert row['codewords_materialized'] is True
        assert row['seed_only_plan'] is False


def test_run_parameter_grid_compact_fast_rejects_dense_signals() -> None:
    params = Fischer2025Parameters(
        n=48,
        k=3,
        epsilon=0.25,
        coding_scheme='structured-balanced',
        compute_code_distance_diagnostics=False,
    )
    with pytest.raises(ValueError, match='SparseSignal'):
        run_parameter_grid(
            [params],
            signal_factory,
            signal_seeds=[1],
            base_plan_seed=100,
            execution_tier=COMPACT_FAST_EXECUTION_TIER,
        )


def test_run_parameter_grid_compact_fast_rejects_random_balanced() -> None:
    with pytest.raises(ValueError, match='structured-balanced'):
        run_parameter_grid(
            [BASE_PARAMS],
            sparse_signal_factory,
            signal_seeds=[1],
            base_plan_seed=100,
            execution_tier=COMPACT_FAST_EXECUTION_TIER,
        )


def test_run_parameter_grid_compact_fast_rejects_diagnostics() -> None:
    params = Fischer2025Parameters(
        n=48,
        k=3,
        epsilon=0.25,
        coding_scheme='structured-balanced',
        compute_code_distance_diagnostics=True,
    )
    with pytest.raises(ValueError, match='compute_code_distance_diagnostics=False'):
        run_parameter_grid(
            [params],
            sparse_signal_factory,
            signal_seeds=[1],
            base_plan_seed=100,
            execution_tier=COMPACT_FAST_EXECUTION_TIER,
        )


def test_target_separation_helpers_match_closed_forms() -> None:
    gaussian = gaussian_tail_std_for_separation(256, 16, head_amplitude=6.0, separation=12.0)
    laplace = laplace_tail_scale_for_separation(256, 16, head_amplitude=6.0, separation=12.0)
    student = student_t_tail_scale_for_separation(256, 16, head_amplitude=6.0, separation=12.0, degrees_of_freedom=4.0)
    assert np.isclose(gaussian * np.sqrt((256 - 16) / 16) * 12.0, 6.0)
    assert np.isclose(laplace * np.sqrt(2.0 * (256 - 16) / 16) * 12.0, 6.0)
    assert np.isclose(student * np.sqrt((4.0 / 2.0) * (256 - 16) / 16) * 12.0, 6.0)


def test_new_signal_generators_produce_expected_shapes() -> None:
    laplace = generate_sparse_plus_laplace_tail_signal(64, 4, np.random.default_rng(1), head_amplitude=6.0, tail_scale=0.04)
    student = generate_sparse_plus_student_t_tail_signal(64, 4, np.random.default_rng(2), head_amplitude=6.0, tail_scale=0.04, degrees_of_freedom=4.0)
    crowded = generate_crowded_shoulder_signal(
        64,
        4,
        np.random.default_rng(3),
        head_amplitude=6.0,
        shoulder_multiplier=2.0,
        shoulder_gap=1.5,
        shoulder_jitter=0.0,
        background_std=0.0,
    )
    compressible = generate_compressible_two_block_signal(
        128,
        16,
        np.random.default_rng(4),
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.92,
        noise_fraction=0.15,
    )
    assert laplace.shape == (64,)
    assert student.shape == (64,)
    assert crowded.shape == (64,)
    assert compressible.shape == (128,)
    assert np.count_nonzero(np.abs(crowded) > 5.0) == 4


def test_compact_signal_models_produce_expected_support_sizes() -> None:
    compressible = generate_compressible_two_block_signal_model(
        128,
        16,
        np.random.default_rng(4),
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.92,
    )
    underestimated = generate_underestimated_k_signal_model(
        128,
        8,
        np.random.default_rng(6),
        total_support_factor=10,
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_end_ratio=0.25,
    )
    assert isinstance(compressible, SparseSignal)
    assert isinstance(underestimated, SparseSignal)
    assert compressible.nnz == 32
    assert underestimated.nnz == 80
    assert compressible.best_k_tail_norm(16) > 0.0
    assert underestimated.best_k_tail_norm(8) > 0.0


def test_compressible_gaussian_cloud_signal_model_has_expected_moment_scale() -> None:
    n = 128
    k = 8
    factor = 0.5
    noise_fraction = 0.15
    base = generate_compressible_two_block_signal_model(
        n,
        k,
        np.random.default_rng(12),
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.92,
    )
    signal = generate_compressible_two_block_gaussian_cloud_signal_model(
        n,
        k,
        np.random.default_rng(12),
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.92,
        noise_fraction=noise_fraction,
        noise_support_log_factor=factor,
    )
    expected_cloud = gaussian_cloud_support_size(n, k, support_log_factor=factor)
    assert signal.nnz <= 2 * k + expected_cloud
    assert signal.nnz >= expected_cloud
    assert signal.best_k_tail_norm(k) > 0.0

    base_dense = base.to_dense()
    target_energy = (noise_fraction * base.best_k_tail_norm(k)) ** 2
    rng = np.random.default_rng(1234)
    observed_energies = []
    for _ in range(256):
        noisy = add_gaussian_noise_cloud_model(
            base,
            k,
            rng,
            noise_fraction=noise_fraction,
            noise_support_log_factor=factor,
        )
        cloud = noisy.to_dense() - base_dense
        observed_energies.append(float(np.dot(cloud, cloud)))

    assert np.isclose(float(np.mean(observed_energies)), target_energy, rtol=0.15)


def test_additional_compact_signal_models_have_expected_shapes() -> None:
    crowded = generate_crowded_shoulder_signal_model(
        128,
        8,
        np.random.default_rng(7),
        head_amplitude=6.0,
        shoulder_multiplier=2.0,
        shoulder_gap=1.0,
        shoulder_jitter=0.0,
    )
    underestimated_flat = generate_underestimated_k_flat_signal_model(
        128,
        8,
        np.random.default_rng(8),
        total_support_factor=10,
        head_amplitude=1.0,
        shoulder_ratio=0.9,
    )
    multiscale = generate_multiscale_block_signal_model(
        128,
        8,
        np.random.default_rng(9),
        total_support_factor=4,
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_end_ratio=0.25,
    )
    assert crowded.nnz == 24
    assert underestimated_flat.nnz == 80
    assert multiscale.nnz == 32
    assert crowded.best_k_tail_norm(8) > 0.0
    assert underestimated_flat.best_k_tail_norm(8) > 0.0
    assert multiscale.best_k_tail_norm(8) > 0.0


def test_compact_signal_normalization_carries_through_new_families() -> None:
    crowded = generate_crowded_shoulder_signal_model(
        128,
        8,
        np.random.default_rng(10),
        head_amplitude=6.0,
        shoulder_multiplier=2.0,
        shoulder_gap=1.0,
        shoulder_jitter=0.0,
    ).normalized_to_l2_norm(1.0)
    multiscale = generate_multiscale_block_signal_model(
        128,
        8,
        np.random.default_rng(11),
        total_support_factor=4,
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_end_ratio=0.25,
    ).normalized_to_l2_norm(1.0)
    cloud = generate_compressible_two_block_gaussian_cloud_signal_model(
        128,
        8,
        np.random.default_rng(12),
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_decay=0.92,
        noise_fraction=0.15,
        noise_support_log_factor=0.5,
    ).normalized_to_l2_norm(1.0)
    assert np.isclose(crowded.l2_norm(), 1.0)
    assert np.isclose(multiscale.l2_norm(), 1.0)
    assert np.isclose(cloud.l2_norm(), 1.0)


def test_sparse_signal_normalization_preserves_support_and_sets_target_l2_norm() -> None:
    signal = generate_underestimated_k_signal_model(
        128,
        8,
        np.random.default_rng(6),
        total_support_factor=10,
        head_amplitude=1.0,
        shoulder_ratio=0.8,
        shoulder_end_ratio=0.25,
    )
    normalized = signal.normalized_to_l2_norm(1.0)
    assert isinstance(normalized, SparseSignal)
    assert np.array_equal(normalized.support, signal.support)
    assert np.all(normalized.values != 0.0)
    assert np.isclose(normalized.l2_norm(), 1.0)
    order_original = np.argsort(np.abs(signal.values), kind='stable')
    order_normalized = np.argsort(np.abs(normalized.values), kind='stable')
    assert np.array_equal(order_original, order_normalized)


def test_sparse_signal_normalization_rejects_nonpositive_targets() -> None:
    signal = generate_exact_sparse_signal_model(32, 4, np.random.default_rng(1), amplitude_low=2.0, amplitude_high=3.0)
    with pytest.raises(ValueError):
        signal.normalized_to_l2_norm(0.0)


def test_compressible_signal_requires_two_k_support() -> None:
    with pytest.raises(ValueError):
        generate_compressible_two_block_signal(31, 16, np.random.default_rng(5))


def test_underestimated_k_signal_shape_and_constraints() -> None:
    signal = generate_underestimated_k_signal(128, 8, np.random.default_rng(6), total_support_factor=10)
    assert signal.shape == (128,)
    assert np.count_nonzero(signal) >= 80

    with pytest.raises(ValueError):
        generate_underestimated_k_signal(63, 8, np.random.default_rng(7), total_support_factor=10)


def test_balanced_code_capacity_grows_fast_enough_for_selected_signature_lengths() -> None:
    assert balanced_codeword_capacity(12) >= 256
    assert balanced_codeword_capacity(16) >= 10_000


def test_evaluate_recovery_reports_support_f1() -> None:
    x = np.array([4.0, 0.0, -3.0, 0.0, 0.5], dtype=float)
    params = Fischer2025Parameters(n=5, k=2, epsilon=0.5)
    del params
    from fastcs.fischer2025 import RecoveryDiagnostics, RecoveryResult

    result = RecoveryResult(
        signal_length=5,
        support=np.array([0, 4], dtype=np.int32),
        values=np.array([4.0, 0.5], dtype=float),
        candidate_support=np.array([0, 4], dtype=np.int32),
        candidate_values=np.array([4.0, 0.5], dtype=float),
        diagnostics=RecoveryDiagnostics(
            tail_estimate_per_k=0.0,
            tail_estimate_total=0.0,
            acceptance_threshold=0.0,
            tail_estimation_model='default',
            bucket_pops=0,
            accepted_candidates=0,
            invalid_decodes=0,
            duplicate_candidates=0,
            below_threshold=0,
            count_sketch_queries=0,
            max_queue_size=0,
            coding_scheme='random-balanced',
            codebook_min_distance=None,
            tail_block_hit_probability=0.0,
        ),
    )
    metrics = evaluate_recovery(x, result, 2)
    assert metrics['support_overlap'] == 1
    assert metrics['support_precision'] == 0.5
    assert metrics['support_recall'] == 0.5
    assert metrics['support_f1'] == 0.5
    assert metrics['top_k_value_relative_l2_error'] > 0.0


def test_sweep_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_sweep.py'
    output = tmp_path / 'sweep.csv'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--output',
            str(output),
            '--n',
            '32',
            '--k',
            '2',
            '--epsilon',
            '0.3',
            '--signal-seeds',
            '1',
            '--grid',
            'alpha_bucket=8,12',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with output.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert 'wrote 2 rows' in completed.stdout
    assert all('support_recall' in row for row in rows)
    assert all('measurement_count' in row for row in rows)


@pytest.mark.parametrize(
    ('signal_family', 'extra_args'),
    [
        ('exact-sparse-model', []),
        ('compressible-two-block-model', ['--shoulder-ratio', '0.8', '--shoulder-decay', '0.92']),
        ('sparse-plus-laplace-tail', ['--target-separation', '8']),
        ('sparse-plus-student-t-tail', ['--target-separation', '8', '--student-t-df', '4']),
        ('crowded-shoulder', ['--shoulder-gap', '1.25']),
        ('underestimated-k-model', ['--total-support-factor', '4']),
    ],
)
def test_sweep_cli_supports_additional_signal_families(
    tmp_path: Path,
    signal_family: str,
    extra_args: list[str],
) -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_sweep.py'
    output = tmp_path / f'{signal_family}.csv'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--output',
            str(output),
            '--n',
            '32',
            '--k',
            '2',
            '--epsilon',
            '0.3',
            '--signal-family',
            signal_family,
            '--signal-seeds',
            '1',
            '--disable-code-distance-diagnostics',
            *extra_args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with output.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert 'wrote 1 rows' in completed.stdout
    assert 'support_recall' in rows[0]
    assert 'measurement_count' in rows[0]


@pytest.mark.parametrize(
    ('signal_family', 'extra_args'),
    [
        ('exact-sparse-model', []),
        ('compressible-two-block-model', ['--shoulder-ratio', '0.8', '--shoulder-decay', '0.92']),
        ('compressible-two-block-gaussian-cloud-model', ['--shoulder-ratio', '0.8', '--shoulder-decay', '0.92', '--noise-fraction', '0.15', '--noise-support-log-factor', '0.5']),
        ('underestimated-k-model', ['--total-support-factor', '4']),
        ('underestimated-k-flat-model', ['--total-support-factor', '4', '--shoulder-ratio', '0.9']),
        ('crowded-shoulder-model', ['--shoulder-multiplier', '2.0', '--shoulder-gap', '1.0']),
        ('multiscale-block-model', ['--total-support-factor', '4', '--shoulder-ratio', '0.8', '--shoulder-end-ratio', '0.25']),
    ],
)
def test_compact_signal_benchmark_cli_supports_signal_families(tmp_path: Path, signal_family: str, extra_args: list[str]) -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_compact_signal_benchmark.py'
    output = tmp_path / f'{signal_family}.csv'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--output',
            str(output),
            '--ns',
            '32',
            '--k',
            '2',
            '--epsilon',
            '0.3',
            '--signal-family',
            signal_family,
            '--signal-seeds',
            '1',
            '--sketch-seeds',
            '11',
            '--target-signal-l2-norm',
            '1.0',
            '--disable-code-distance-diagnostics',
            *extra_args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with output.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert all(row['execution_tier'] == COMPACT_FAST_EXECUTION_TIER for row in rows)
    assert all(abs(float(row['signal_l2_norm']) - 1.0) < 1e-8 for row in rows)
    assert all(row['signal_representation'] == 'sparse' for row in rows)
    assert all(row['seed_only_plan'] == 'True' for row in rows)
    assert f'execution_tier={COMPACT_FAST_EXECUTION_TIER}' in completed.stdout
    assert 'mean_signal_l2_norm=1.000000' in completed.stdout
    assert 'wrote 1 rows' in completed.stdout


def test_compact_signal_experiment_cli_smoke() -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_compact_signal_experiment.py'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--n',
            '32',
            '--k',
            '2',
            '--epsilon',
            '0.3',
            '--repetitions',
            '2',
            '--signal-family',
            'compressible-two-block-gaussian-cloud-model',
            '--head-amplitude',
            '1.0',
            '--shoulder-ratio',
            '0.8',
            '--shoulder-decay',
            '0.92',
            '--noise-fraction',
            '0.15',
            '--noise-support-log-factor',
            '0.5',
            '--target-signal-l2-norm',
            '1.0',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert f'execution_tier: {COMPACT_FAST_EXECUTION_TIER}' in completed.stdout
    assert '[measurements]' in completed.stdout
    assert 'measurement_count:' in completed.stdout
    assert 'c_constant:' in completed.stdout
    assert 'target_signal_l2_norm:' in completed.stdout
    assert 'noise_fraction:' in completed.stdout
    assert 'noise_support_log_factor:' in completed.stdout
    assert 'mean_signal_l2_norm: 1.000000' in completed.stdout
    assert 'absolute_l2_error_mean:' in completed.stdout
    assert 'r_mean:' in completed.stdout
    assert 'experiment_wall_clock_seconds:' in completed.stdout


def test_compact_signal_experiment_cli_rejects_random_balanced() -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_compact_signal_experiment.py'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--n',
            '32',
            '--k',
            '2',
            '--epsilon',
            '0.3',
            '--repetitions',
            '1',
            '--signal-family',
            'exact-sparse-model',
            '--coding-scheme',
            'random-balanced',
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert 'structured-balanced' in completed.stderr


def test_benchmark_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_benchmark.py'
    output_dir = tmp_path / 'benchmark'
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            '--output-dir',
            str(output_dir),
            '--small-k',
            '8',
            '--large-k',
            '8',
            '--mid-k',
            '8',
            '--signal-seeds-small',
            '1,2',
            '--signal-seeds-large',
            '3,4',
            '--sketch-seeds-small',
            '11,12',
            '--sketch-seeds-large',
            '21,22',
            '--top-configs',
            '1',
            '--core-limit',
            '1',
            '--profile-limit',
            '1',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'selected configs:' in completed.stdout or 'no configs selected' in completed.stdout
    assert (output_dir / 'data' / 'fischer2025-compressible-small-summary.csv').exists()
    assert (output_dir / 'data' / 'fischer2025-compressible-large-summary.csv').exists()
    assert (output_dir / 'data' / 'fischer2025-compressible-summary.json').exists()
    assert (output_dir / 'figures' / 'fischer2025-compressible-c-vs-success.png').exists()
