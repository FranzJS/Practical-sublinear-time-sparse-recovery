from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fischer2025 import Fischer2025Measurement, Fischer2025Plan
from .signals import SparseSignal


@dataclass(frozen=True)
class GaussianBackgroundSummary:
    sigma: float
    signal_length: int
    bucket_rows: int
    count_sketch_rows: int
    tail_rows: int


def measurement_operator_matrix_for_gaussian_background(plan: Fischer2025Plan) -> np.ndarray:
    columns: list[np.ndarray] = []
    for index in range(plan.params.n):
        measurement = plan.measure_sparse(
            np.array([index], dtype=np.int32),
            np.array([1.0], dtype=float),
        )
        columns.append(_measurement_vector(measurement))
    return np.column_stack(columns)


def _measurement_vector(measurement: Fischer2025Measurement) -> np.ndarray:
    return np.concatenate(
        [
            measurement.bucket_table.reshape(-1),
            measurement.count_sketch_measurement.table.reshape(-1),
            measurement.tail_measurement.values.reshape(-1),
        ]
    )


def measurement_covariance_for_gaussian_background(plan: Fischer2025Plan, *, sigma: float) -> np.ndarray:
    if sigma < 0:
        raise ValueError('sigma must be non-negative')
    if sigma == 0:
        zero_measurement = plan.measure_sparse(np.array([], dtype=np.int32), np.array([], dtype=float))
        size = _measurement_vector(zero_measurement).size
        return np.zeros((size, size), dtype=float)

    operator = measurement_operator_matrix_for_gaussian_background(plan)
    return (sigma * sigma) * (operator @ operator.T)


def sample_gaussian_background_measurement(
    plan: Fischer2025Plan,
    rng: np.random.Generator,
    *,
    sigma: float,
    operator_matrix: np.ndarray | None = None,
) -> Fischer2025Measurement:
    if sigma < 0:
        raise ValueError('sigma must be non-negative')

    if operator_matrix is None:
        operator_matrix = measurement_operator_matrix_for_gaussian_background(plan)
    if operator_matrix.shape[1] != plan.params.n:
        raise ValueError('operator_matrix has incompatible shape')

    gaussian_coordinates = rng.normal(loc=0.0, scale=sigma, size=plan.params.n)
    sample = operator_matrix @ gaussian_coordinates

    bucket_size = plan.params.bucket_count * plan.params.signature_length
    count_sketch_size = plan.params.count_sketch_depth * plan.params.count_sketch_width

    bucket_flat = sample[:bucket_size]
    count_sketch_flat = sample[bucket_size:bucket_size + count_sketch_size]
    tail_values = sample[bucket_size + count_sketch_size:]

    zero = plan.measure_sparse(np.array([], dtype=np.int32), np.array([], dtype=float))
    return Fischer2025Measurement(
        tail_measurement=zero.tail_measurement.__class__(tail_values),
        count_sketch_measurement=zero.count_sketch_measurement.__class__(count_sketch_flat.reshape(plan.params.count_sketch_depth, plan.params.count_sketch_width)),
        bucket_table=bucket_flat.reshape(plan.params.bucket_count, plan.params.signature_length),
    )


def sample_sparse_plus_gaussian_background_measurement(
    plan: Fischer2025Plan,
    signal: SparseSignal,
    rng: np.random.Generator,
    *,
    sigma: float,
    operator_matrix: np.ndarray | None = None,
) -> Fischer2025Measurement:
    if signal.n != plan.params.n:
        raise ValueError(f'signal length {signal.n} does not match plan length {plan.params.n}')
    sparse_measurement = plan.measure_signal(signal)
    background_measurement = sample_gaussian_background_measurement(plan, rng, sigma=sigma, operator_matrix=operator_matrix)
    return sparse_measurement + background_measurement
