from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CosampResult:
    support: np.ndarray
    values: np.ndarray
    iterations: int
    final_residual_norm: float
    converged: bool


def gaussian_measurement_matrix(
    m: int,
    n: int,
    rng: np.random.Generator,
    *,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    if m < 1 or n < 1:
        raise ValueError('m and n must be positive')
    matrix = rng.normal(loc=0.0, scale=1.0 / np.sqrt(m), size=(m, n))
    return matrix.astype(dtype, copy=False)


def gaussian_measure(
    signal: np.ndarray,
    *,
    m: int,
    rng: np.random.Generator,
    dtype: np.dtype | type = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    vector = np.asarray(signal, dtype=dtype)
    if vector.ndim != 1:
        raise ValueError('signal must be one-dimensional')
    matrix = gaussian_measurement_matrix(m, vector.size, rng, dtype=dtype)
    return matrix, matrix @ vector


def _largest_by_magnitude(values: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.array([], dtype=np.int64)
    count = min(count, values.size)
    if count == values.size:
        return np.arange(values.size, dtype=np.int64)
    selected = np.argpartition(np.abs(values), -count)[-count:]
    return selected.astype(np.int64, copy=False)


def cosamp(
    matrix: np.ndarray,
    measurements: np.ndarray,
    output_sparsity: int,
    *,
    max_iters: int = 10,
    tol: float = 1e-4,
    rcond: float | None = None,
) -> CosampResult:
    if output_sparsity < 1:
        raise ValueError('output_sparsity must be positive')
    if max_iters < 1:
        raise ValueError('max_iters must be positive')
    if tol < 0.0:
        raise ValueError('tol must be non-negative')

    a = np.asarray(matrix, dtype=float)
    y = np.asarray(measurements, dtype=float)
    if a.ndim != 2 or y.ndim != 1 or a.shape[0] != y.size:
        raise ValueError('incompatible matrix and measurement shapes')
    m, n = a.shape
    del m
    s = min(output_sparsity, n)

    support = np.array([], dtype=np.int64)
    values = np.array([], dtype=float)
    residual = y.copy()
    y_norm = float(np.linalg.norm(y))
    stop_scale = max(y_norm, np.finfo(float).eps)
    previous_residual_norm = float(np.linalg.norm(residual))
    converged = previous_residual_norm <= tol * stop_scale

    iteration = 0
    for iteration in range(1, max_iters + 1):
        proxy = a.T @ residual
        omega = _largest_by_magnitude(proxy, 2 * s)
        merged = np.union1d(support, omega).astype(np.int64, copy=False)
        if merged.size == 0:
            converged = True
            break

        coeffs, *_ = np.linalg.lstsq(a[:, merged], y, rcond=rcond)
        keep_local = _largest_by_magnitude(coeffs, s)
        support = merged[keep_local]
        order = np.argsort(support)
        support = support[order]

        values, *_ = np.linalg.lstsq(a[:, support], y, rcond=rcond)
        residual = y - a[:, support] @ values
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= tol * stop_scale:
            converged = True
            previous_residual_norm = residual_norm
            break
        if previous_residual_norm > 0.0 and abs(previous_residual_norm - residual_norm) <= tol * previous_residual_norm:
            converged = True
            previous_residual_norm = residual_norm
            break
        previous_residual_norm = residual_norm

    return CosampResult(
        support=support,
        values=values,
        iterations=iteration,
        final_residual_norm=previous_residual_norm,
        converged=converged,
    )


def gaussian_cosamp_recover(
    signal: np.ndarray,
    *,
    m: int,
    output_sparsity: int,
    rng: np.random.Generator,
    max_iters: int = 10,
    tol: float = 1e-4,
) -> tuple[np.ndarray, CosampResult]:
    matrix, measurements = gaussian_measure(signal, m=m, rng=rng)
    return measurements, cosamp(matrix, measurements, output_sparsity, max_iters=max_iters, tol=tol)
