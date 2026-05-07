from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fastcs.tail_estimation import TailEstimatorPlan


@given(
    st.lists(st.floats(min_value=-3, max_value=3, allow_nan=False, allow_infinity=False), min_size=10, max_size=10),
    st.lists(st.floats(min_value=-3, max_value=3, allow_nan=False, allow_infinity=False), min_size=10, max_size=10),
)
@settings(max_examples=20)
def test_tail_measurements_are_linear(xs: list[float], ys: list[float]) -> None:
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    plan = TailEstimatorPlan.random(n=10, k=2, alpha_sample=16, c0=32, repetitions=9, rng=np.random.default_rng(9))
    combined = plan.measure(x + y)
    separate = plan.measure(x) + plan.measure(y)
    assert np.allclose(combined.values, separate.values)


def test_tail_estimator_zero_signal_returns_zero() -> None:
    plan = TailEstimatorPlan.random(n=16, k=4, alpha_sample=16, c0=64, repetitions=11, rng=np.random.default_rng(1))
    measurement = plan.measure(np.zeros(16, dtype=float))
    assert np.allclose(measurement.values, 0.0)
    assert plan.estimate_per_k_from_measurement(measurement) == 0.0
    assert plan.estimate_total_from_measurement(measurement) == 0.0


def test_tail_estimator_scales_quadratically_with_signal_amplitude() -> None:
    rng = np.random.default_rng(5)
    plan = TailEstimatorPlan.random(n=32, k=4, alpha_sample=32, c0=64, repetitions=15, rng=rng)
    x = rng.normal(size=32)
    base = plan.measure(x)
    scaled = plan.measure(3.0 * x)
    assert np.allclose(scaled.values, 3.0 * base.values)
    assert np.isclose(plan.estimate_per_k_from_measurement(scaled), 9.0 * plan.estimate_per_k_from_measurement(base))


def test_block_hit_probability_matches_formula() -> None:
    plan = TailEstimatorPlan.random(n=64, k=4, alpha_sample=100, c0=128, repetitions=9, rng=np.random.default_rng(2))
    expected = 1.0 - (1.0 - plan.sample_probability) ** (plan.c0 * plan.k)
    assert np.isclose(plan.block_hit_probability(), expected)


def test_tail_estimator_scale_factor_modes_are_exposed() -> None:
    default_mode = TailEstimatorPlan.random(n=64, k=4, alpha_sample=16, c0=32, repetitions=9, rng=np.random.default_rng(2), estimation_model='default')
    alpha = TailEstimatorPlan.random(
        n=64,
        k=4,
        alpha_sample=16,
        c0=32,
        repetitions=9,
        rng=np.random.default_rng(2),
        estimation_model='alpha-calibrated',
    )
    alpha_hit = TailEstimatorPlan.random(
        n=64,
        k=4,
        alpha_sample=16,
        c0=32,
        repetitions=9,
        rng=np.random.default_rng(2),
        estimation_model='alpha-hit-calibrated',
    )
    assert default_mode.estimate_scale_factor() == 1.0
    assert np.isclose(alpha.estimate_scale_factor(), 16.0)
    assert alpha_hit.estimate_scale_factor() > alpha.estimate_scale_factor()


def test_tail_estimator_legacy_alias_normalizes_to_default() -> None:
    plan = TailEstimatorPlan.random(
        n=64,
        k=4,
        alpha_sample=16,
        c0=32,
        repetitions=9,
        rng=np.random.default_rng(2),
        estimation_model='legacy',
    )
    assert plan.estimation_model == 'default'


def test_tail_estimator_sparse_measurement_matches_dense_measurement() -> None:
    plan = TailEstimatorPlan.random(n=48, k=4, alpha_sample=24, c0=64, repetitions=13, rng=np.random.default_rng(7))
    support = np.array([4, 11, 29], dtype=np.int32)
    values = np.array([2.0, -1.25, 0.5], dtype=float)
    dense = np.zeros(48, dtype=float)
    dense[support] = values
    sparse_measurement = plan.measure_sparse(support, values)
    dense_measurement = plan.measure(dense)
    assert np.allclose(sparse_measurement.values, dense_measurement.values)


def test_tail_estimator_random_plan_is_seed_only_by_default() -> None:
    plan = TailEstimatorPlan.random(n=32, k=4, alpha_sample=16, c0=64, repetitions=9, rng=np.random.default_rng(4))
    assert not plan.is_materialized
    assert plan.masks is None
    assert plan.weights is None
