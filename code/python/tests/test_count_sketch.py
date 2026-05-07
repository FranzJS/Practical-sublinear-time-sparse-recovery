from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fastcs.count_sketch import CountSketchPlan


@given(
    st.lists(st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False), min_size=8, max_size=8),
    st.lists(st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False), min_size=8, max_size=8),
)
@settings(max_examples=20)
def test_count_sketch_measurement_is_linear(xs: list[float], ys: list[float]) -> None:
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    plan = CountSketchPlan.random(n=8, width=17, depth=5, rng=np.random.default_rng(21))
    xy = plan.measure(x + y)
    separate = plan.measure(x) + plan.measure(y)
    assert np.allclose(xy.table, separate.table)


def test_count_sketch_is_exact_on_one_sparse_signal() -> None:
    plan = CountSketchPlan.random(n=32, width=23, depth=7, rng=np.random.default_rng(4))
    x = np.zeros(32, dtype=float)
    x[11] = -3.25
    measurement = plan.measure(x)
    estimate = plan.query(measurement, 11)
    assert estimate == x[11]


def test_count_sketch_vector_queries_match_scalar_queries() -> None:
    rng = np.random.default_rng(12)
    plan = CountSketchPlan.random(n=20, width=29, depth=5, rng=rng)
    x = rng.normal(size=20)
    measurement = plan.measure(x)
    batch = plan.query(measurement, np.array([1, 5, 7, 19]))
    scalar = np.array([plan.query(measurement, idx) for idx in [1, 5, 7, 19]])
    assert np.allclose(batch, scalar)


def test_count_sketch_sparse_measurement_matches_dense_measurement() -> None:
    plan = CountSketchPlan.random(n=40, width=31, depth=7, rng=np.random.default_rng(9))
    support = np.array([2, 7, 18, 25], dtype=np.int32)
    values = np.array([1.5, -2.0, 0.75, 3.25], dtype=float)
    dense = np.zeros(40, dtype=float)
    dense[support] = values
    sparse_measurement = plan.measure_sparse(support, values)
    dense_measurement = plan.measure(dense)
    assert np.allclose(sparse_measurement.table, dense_measurement.table)


def test_count_sketch_random_plan_is_seed_only_by_default() -> None:
    plan = CountSketchPlan.random(n=20, width=17, depth=5, rng=np.random.default_rng(3))
    assert not plan.is_materialized
    assert plan.buckets is None
    assert plan.signs is None
