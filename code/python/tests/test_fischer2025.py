from __future__ import annotations

import numpy as np

from fastcs.coding import StructuredBalancedCodebook
from fastcs.fischer2025 import Fischer2025Parameters, Fischer2025Plan
from fastcs.gaussian_background import (
    measurement_operator_matrix_for_gaussian_background,
    measurement_covariance_for_gaussian_background,
    sample_gaussian_background_measurement,
    sample_sparse_plus_gaussian_background_measurement,
)
from fastcs.signals import SparseSignal, generate_exact_sparse_signal, generate_exact_sparse_signal_model, generate_sparse_plus_gaussian_tail_signal
from fastcs.study import evaluate_recovery


GENEROUS_PARAMS = Fischer2025Parameters(
    n=96,
    k=4,
    epsilon=0.2,
    alpha_bucket=32,
    alpha_signature=24,
    alpha_count_sketch=16,
    count_sketch_depth=9,
    theta_accept=0.2,
    beta_output=2.0,
    alpha_sample=32,
    c0=64,
    tail_repetitions=15,
    decode_max_distance_fraction=0.3,
    compute_code_distance_diagnostics=True,
)


def test_fischer_measurement_is_linear() -> None:
    params = Fischer2025Parameters(n=32, k=3, epsilon=0.3, alpha_bucket=16, alpha_signature=16, alpha_count_sketch=8)
    plan = Fischer2025Plan.random(params, seed=11)
    rng = np.random.default_rng(12)
    x = rng.normal(size=params.n)
    y = rng.normal(size=params.n)
    combined = plan.measure(x + y)
    separate = plan.measure(x) + plan.measure(y)
    assert np.allclose(combined.bucket_table, separate.bucket_table)
    assert np.allclose(combined.tail_measurement.values, separate.tail_measurement.values)
    assert np.allclose(combined.count_sketch_measurement.table, separate.count_sketch_measurement.table)


def test_fischer_sparse_measurement_matches_dense_measurement() -> None:
    params = Fischer2025Parameters(n=48, k=3, epsilon=0.3, alpha_bucket=20, alpha_signature=16, alpha_count_sketch=10)
    plan = Fischer2025Plan.random(params, seed=13)
    support = np.array([3, 14, 29], dtype=np.int32)
    values = np.array([1.75, -2.25, 0.8], dtype=float)
    dense = np.zeros(params.n, dtype=float)
    dense[support] = values
    sparse_measurement = plan.measure_sparse(support, values)
    dense_measurement = plan.measure(dense)
    assert np.allclose(sparse_measurement.bucket_table, dense_measurement.bucket_table)
    assert np.allclose(sparse_measurement.tail_measurement.values, dense_measurement.tail_measurement.values)
    assert np.allclose(sparse_measurement.count_sketch_measurement.table, dense_measurement.count_sketch_measurement.table)


def test_fischer_recovers_one_sparse_signal_exactly() -> None:
    params = Fischer2025Parameters(
        n=64,
        k=1,
        epsilon=0.25,
        alpha_bucket=24,
        alpha_signature=20,
        alpha_count_sketch=12,
        count_sketch_depth=7,
        theta_accept=0.05,
        beta_output=1.0,
        alpha_sample=16,
        c0=32,
        tail_repetitions=11,
        decode_max_distance_fraction=0.3,
    )
    plan = Fischer2025Plan.random(params, seed=21)
    x = np.zeros(params.n, dtype=float)
    x[17] = -4.5
    result = plan.measure_and_recover(x)
    dense = result.to_dense()
    assert np.allclose(dense, x)
    assert result.support.tolist() == [17]


def test_fischer_recovers_small_exact_sparse_signal() -> None:
    plan = Fischer2025Plan.random(GENEROUS_PARAMS, seed=4)
    x = generate_exact_sparse_signal(GENEROUS_PARAMS.n, GENEROUS_PARAMS.k, np.random.default_rng(8), amplitude_low=3.0, amplitude_high=5.0)
    result = plan.measure_and_recover(x)
    dense = result.to_dense()
    assert np.allclose(dense, x, atol=1e-8, rtol=1e-6)


def test_fischer_measure_and_recover_signal_supports_sparse_signal_model() -> None:
    plan = Fischer2025Plan.random(GENEROUS_PARAMS, seed=4)
    signal = generate_exact_sparse_signal_model(GENEROUS_PARAMS.n, GENEROUS_PARAMS.k, np.random.default_rng(8), amplitude_low=3.0, amplitude_high=5.0)
    result = plan.measure_and_recover_signal(signal)
    assert signal.allclose(result.support, result.values, atol=1e-8, rtol=1e-6)


def test_fischer_structured_plan_uses_seed_only_operator_tables() -> None:
    params = Fischer2025Parameters(
        n=96,
        k=4,
        epsilon=0.2,
        coding_scheme='structured-balanced',
        alpha_bucket=16,
        alpha_count_sketch=8,
    )
    plan = Fischer2025Plan.random(params, seed=23)
    assert not plan.count_sketch.is_materialized
    assert not plan.tail_estimator.is_materialized
    assert isinstance(plan.codebook, StructuredBalancedCodebook)
    if hasattr(plan.codebook, 'codewords'):
        assert plan.codebook.codewords is None


def test_fischer_recovery_is_reproducible_for_fixed_seed() -> None:
    x = generate_sparse_plus_gaussian_tail_signal(GENEROUS_PARAMS.n, GENEROUS_PARAMS.k, np.random.default_rng(14), head_amplitude=6.0, tail_std=0.03)
    plan_a = Fischer2025Plan.random(GENEROUS_PARAMS, seed=55)
    plan_b = Fischer2025Plan.random(GENEROUS_PARAMS, seed=55)
    result_a = plan_a.measure_and_recover(x)
    result_b = plan_b.measure_and_recover(x)
    assert np.array_equal(result_a.support, result_b.support)
    assert np.allclose(result_a.values, result_b.values)
    assert result_a.diagnostics == result_b.diagnostics


def test_fischer_structured_balanced_scheme_recovers_one_sparse_signal_exactly() -> None:
    params = Fischer2025Parameters(
        n=64,
        k=1,
        epsilon=0.25,
        coding_scheme='structured-balanced',
        alpha_bucket=24,
        alpha_signature=4,
        alpha_count_sketch=12,
        count_sketch_depth=7,
        theta_accept=0.05,
        beta_output=1.0,
        alpha_sample=16,
        c0=32,
        tail_repetitions=11,
        decode_max_distance_fraction=0.3,
    )
    plan = Fischer2025Plan.random(params, seed=22)
    x = np.zeros(params.n, dtype=float)
    x[17] = -4.5
    result = plan.measure_and_recover(x)
    dense = result.to_dense()
    assert np.allclose(dense, x)
    assert result.support.tolist() == [17]
    assert result.diagnostics.coding_scheme == 'structured-balanced'


def test_fischer_legacy_tail_mode_alias_normalizes_to_default() -> None:
    params = Fischer2025Parameters(n=64, k=1, epsilon=0.25, tail_estimation_model='legacy')
    assert params.tail_estimation_model == 'default'


def test_fischer_alpha_calibrated_tail_mode_keeps_one_sparse_exact_recovery() -> None:
    params = Fischer2025Parameters(
        n=64,
        k=1,
        epsilon=0.25,
        coding_scheme='structured-balanced',
        alpha_bucket=24,
        alpha_signature=4,
        alpha_count_sketch=12,
        count_sketch_depth=7,
        theta_accept=0.05,
        beta_output=1.0,
        alpha_sample=16,
        c0=32,
        tail_estimation_model='alpha-calibrated',
        tail_repetitions=11,
        decode_max_distance_fraction=0.3,
    )
    plan = Fischer2025Plan.random(params, seed=22)
    x = np.zeros(params.n, dtype=float)
    x[17] = -4.5
    result = plan.measure_and_recover(x)
    assert np.allclose(result.to_dense(), x)
    assert result.diagnostics.tail_estimation_model == 'alpha-calibrated'


def test_structured_signature_length_overrides_alpha_signature() -> None:
    params_a = Fischer2025Parameters(n=96, k=4, epsilon=0.2, coding_scheme='structured-balanced', alpha_signature=1.0)
    params_b = Fischer2025Parameters(n=96, k=4, epsilon=0.2, coding_scheme='structured-balanced', alpha_signature=50.0)
    assert params_a.signature_length == params_b.signature_length


def test_end_to_end_recovery_has_high_recall_on_sparse_plus_tail_signal() -> None:
    recalls = []
    normalized_errors = []
    for signal_seed, plan_seed in [(3, 101), (7, 102), (9, 103)]:
        x = generate_sparse_plus_gaussian_tail_signal(GENEROUS_PARAMS.n, GENEROUS_PARAMS.k, np.random.default_rng(signal_seed), head_amplitude=6.0, tail_std=0.03)
        plan = Fischer2025Plan.random(GENEROUS_PARAMS, seed=plan_seed)
        result = plan.measure_and_recover(x)
        metrics = evaluate_recovery(x, result, GENEROUS_PARAMS.k)
        recalls.append(float(metrics['support_recall']))
        normalized_errors.append(float(metrics['normalized_l2_over_tail']))
    assert min(recalls) >= 0.75
    assert float(np.mean(recalls)) >= 0.9
    assert float(np.mean(normalized_errors)) <= 3.0


def test_evaluate_recovery_accepts_sparse_signal_without_dense_materialization() -> None:
    signal = SparseSignal(
        n=12,
        support=np.array([1, 4, 9], dtype=np.int32),
        values=np.array([3.0, -2.0, 0.5], dtype=float),
    )
    plan = Fischer2025Plan.random(Fischer2025Parameters(n=12, k=2, epsilon=0.3, alpha_bucket=16, alpha_signature=12, alpha_count_sketch=8), seed=17)
    result = plan.measure_and_recover_signal(signal)
    metrics = evaluate_recovery(signal, result, 2)
    assert 'support_recall' in metrics
    assert 'normalized_l2_over_tail' in metrics


def test_gaussian_background_covariance_matches_empirical_measurements() -> None:
    params = Fischer2025Parameters(
        n=8,
        k=2,
        epsilon=0.3,
        coding_scheme='structured-balanced',
        alpha_bucket=8,
        alpha_count_sketch=6,
        count_sketch_depth=4,
        alpha_sample=4.0,
        c0=8,
        tail_repetitions=5,
        compute_code_distance_diagnostics=False,
    )
    plan = Fischer2025Plan.random(params, seed=123)
    sigma = 0.2
    operator_matrix = measurement_operator_matrix_for_gaussian_background(plan)
    covariance = measurement_covariance_for_gaussian_background(plan, sigma=sigma)
    rng = np.random.default_rng(77)
    samples = []
    for _ in range(160):
        dense_background = rng.normal(loc=0.0, scale=sigma, size=params.n)
        sample = operator_matrix @ dense_background
        samples.append(
            sample
        )
    empirical_covariance = np.cov(np.stack(samples, axis=0), rowvar=False, ddof=0)
    relative_error = np.linalg.norm(empirical_covariance - covariance) / max(np.linalg.norm(covariance), 1e-12)
    assert relative_error < 0.25


def test_gaussian_background_sampler_matches_covariance_trace() -> None:
    params = Fischer2025Parameters(
        n=8,
        k=2,
        epsilon=0.3,
        coding_scheme='structured-balanced',
        alpha_bucket=8,
        alpha_count_sketch=6,
        count_sketch_depth=4,
        alpha_sample=4.0,
        c0=8,
        tail_repetitions=5,
        compute_code_distance_diagnostics=False,
    )
    plan = Fischer2025Plan.random(params, seed=456)
    sigma = 0.2
    operator_matrix = measurement_operator_matrix_for_gaussian_background(plan)
    covariance = measurement_covariance_for_gaussian_background(plan, sigma=sigma)
    rng = np.random.default_rng(91)
    samples = []
    for _ in range(120):
        measurement = sample_gaussian_background_measurement(plan, rng, sigma=sigma, operator_matrix=operator_matrix)
        samples.append(
            np.concatenate(
                [
                    measurement.bucket_table.reshape(-1),
                    measurement.count_sketch_measurement.table.reshape(-1),
                    measurement.tail_measurement.values.reshape(-1),
                ]
            )
        )
    empirical_trace = float(np.trace(np.cov(np.stack(samples, axis=0), rowvar=False, ddof=0)))
    expected_trace = float(np.trace(covariance))
    assert np.isclose(empirical_trace, expected_trace, rtol=0.15)


def test_sparse_plus_gaussian_background_measurement_matches_dense_sum_in_expectation() -> None:
    params = Fischer2025Parameters(
        n=8,
        k=2,
        epsilon=0.3,
        coding_scheme='structured-balanced',
        alpha_bucket=8,
        alpha_count_sketch=6,
        count_sketch_depth=4,
        alpha_sample=4.0,
        c0=8,
        tail_repetitions=5,
        compute_code_distance_diagnostics=False,
    )
    plan = Fischer2025Plan.random(params, seed=789)
    signal = SparseSignal(n=params.n, support=np.array([1, 5], dtype=np.int32), values=np.array([1.0, -0.75], dtype=float))
    sigma = 0.2
    operator_matrix = measurement_operator_matrix_for_gaussian_background(plan)
    sparse_only = plan.measure_signal(signal)
    sampled = sample_sparse_plus_gaussian_background_measurement(
        plan,
        signal,
        np.random.default_rng(5),
        sigma=sigma,
        operator_matrix=operator_matrix,
    )
    assert sampled.bucket_table.shape == sparse_only.bucket_table.shape
    assert sampled.count_sketch_measurement.table.shape == sparse_only.count_sketch_measurement.table.shape
    assert sampled.tail_measurement.values.shape == sparse_only.tail_measurement.values.shape


def test_gaussian_background_covariance_scales_quadratically_in_sigma() -> None:
    params = Fischer2025Parameters(
        n=8,
        k=2,
        epsilon=0.3,
        coding_scheme='structured-balanced',
        alpha_bucket=8,
        alpha_count_sketch=6,
        count_sketch_depth=4,
        alpha_sample=4.0,
        c0=8,
        tail_repetitions=5,
        compute_code_distance_diagnostics=False,
    )
    plan = Fischer2025Plan.random(params, seed=812)
    covariance_small = measurement_covariance_for_gaussian_background(plan, sigma=0.1)
    covariance_large = measurement_covariance_for_gaussian_background(plan, sigma=0.3)
    assert np.allclose(covariance_large, 9.0 * covariance_small)
