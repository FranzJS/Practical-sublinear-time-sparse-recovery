from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .indexing import as_index_array, as_numpy_indexer, empty_index_array, validate_index_range

_SIGNS = np.array([-1.0, 1.0], dtype=float)
_INT64_INFO = np.iinfo(np.int64)


@dataclass(frozen=True)
class SparseSignal:
    n: int
    support: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError('n must be positive')
        support = as_index_array(self.support, n=self.n)
        values = np.asarray(self.values, dtype=float)
        if support.ndim != 1 or values.ndim != 1:
            raise ValueError('support and values must be one-dimensional')
        if support.shape != values.shape:
            raise ValueError('support and values must have matching shapes')
        validate_index_range(support, self.n, error_message='support index out of range')

        if support.size:
            order = np.argsort(support, kind='stable')
            support = support[order]
            values = values[order]
            unique, inverse = np.unique(support, return_inverse=True)
            if unique.size != support.size:
                merged = np.zeros(unique.size, dtype=float)
                np.add.at(merged, inverse, values)
                support = as_index_array(unique, n=self.n)
                values = merged
            keep = values != 0.0
            support = support[keep]
            values = values[keep]

        object.__setattr__(self, 'support', support)
        object.__setattr__(self, 'values', values)

    @property
    def nnz(self) -> int:
        return int(self.support.size)

    def l2_norm(self) -> float:
        return float(np.linalg.norm(self.values))

    def normalized_to_l2_norm(self, target_l2_norm: float) -> 'SparseSignal':
        if not np.isfinite(target_l2_norm) or target_l2_norm <= 0.0:
            raise ValueError('target_l2_norm must be positive and finite')
        current_l2_norm = self.l2_norm()
        if current_l2_norm == 0.0:
            raise ValueError('cannot normalize a zero signal')
        if current_l2_norm == target_l2_norm:
            return self
        scale = target_l2_norm / current_l2_norm
        return SparseSignal(n=self.n, support=self.support, values=self.values * scale)

    def to_dense(self, length: int | None = None) -> np.ndarray:
        target_length = self.n if length is None else length
        if target_length != self.n:
            raise ValueError(f'expected dense length {self.n}, got {target_length}')
        dense = np.zeros(self.n, dtype=float)
        dense[as_numpy_indexer(self.support)] = self.values
        return dense

    def top_k_support(self, k: int) -> np.ndarray:
        if k <= 0 or self.support.size == 0:
            return empty_index_array(n=self.n)
        k = min(k, self.support.size)
        order = np.argsort(np.abs(self.values), kind='stable')
        selected = self.support[order[-k:]]
        return as_index_array(np.sort(selected), n=self.n)

    def best_k_tail_norm(self, k: int) -> float:
        if k <= 0:
            return float(np.linalg.norm(self.values))
        if k >= self.support.size:
            return 0.0
        order = np.argsort(np.abs(self.values), kind='stable')
        tail_values = self.values[order[:-k]]
        return float(np.linalg.norm(tail_values))

    def error_norm_against(self, support: np.ndarray, values: np.ndarray) -> float:
        estimate_support = as_index_array(support, n=self.n)
        estimate = {int(index): float(value) for index, value in zip(estimate_support, np.asarray(values, dtype=float), strict=True)}
        residual = {int(index): float(value) for index, value in zip(self.support.tolist(), self.values.tolist(), strict=True)}
        for index, value in estimate.items():
            residual[index] = residual.get(index, 0.0) - value
        return math.sqrt(sum(value * value for value in residual.values()))

    def allclose(self, support: np.ndarray, values: np.ndarray, *, atol: float = 1e-8, rtol: float = 1e-6) -> bool:
        estimate_support = as_index_array(support, n=self.n)
        estimate = {int(index): float(value) for index, value in zip(estimate_support, np.asarray(values, dtype=float), strict=True)}
        truth = {int(index): float(value) for index, value in zip(self.support.tolist(), self.values.tolist(), strict=True)}
        keys = set(estimate) | set(truth)
        return all(np.isclose(truth.get(key, 0.0), estimate.get(key, 0.0), atol=atol, rtol=rtol) for key in keys)


def _validate_n_k(n: int, k: int) -> None:
    if n < 1 or k < 0 or k > n:
        raise ValueError('invalid n or k')


def _sample_support(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    if count == 0:
        return empty_index_array(n=n)
    if count < 0 or count > n:
        raise ValueError('support size must lie in [0, n]')
    if n <= _INT64_INFO.max:
        return as_index_array(rng.choice(n, size=count, replace=False), n=n)

    # For huge ambient dimensions, use byte-based rejection sampling to draw
    # Python integers uniformly without forcing NumPy to materialize a range.
    selected: list[int] = []
    seen: set[int] = set()
    byte_count = max(1, (n - 1).bit_length() + 7)
    byte_count //= 8
    modulus = 1 << (8 * byte_count)
    limit = modulus - (modulus % n)

    while len(selected) < count:
        candidate = int.from_bytes(rng.bytes(byte_count), 'little')
        if candidate >= limit:
            continue
        sampled = candidate % n
        if sampled in seen:
            continue
        seen.add(sampled)
        selected.append(sampled)
    return as_index_array(selected, n=n)


def _sample_signed_amplitudes(
    rng: np.random.Generator,
    count: int,
    *,
    amplitude_low: float,
    amplitude_high: float,
) -> np.ndarray:
    if count == 0:
        return np.array([], dtype=float)
    if amplitude_low < 0 or amplitude_high < amplitude_low:
        raise ValueError('invalid amplitude range')
    magnitudes = rng.uniform(amplitude_low, amplitude_high, size=count)
    signs = rng.choice(_SIGNS, size=count, replace=True)
    return signs * magnitudes


def gaussian_tail_std_for_separation(
    n: int,
    k: int,
    *,
    head_amplitude: float,
    separation: float,
) -> float:
    _validate_n_k(n, k)
    if k < 1:
        raise ValueError('k must be positive')
    if head_amplitude < 0:
        raise ValueError('head_amplitude must be non-negative')
    if separation <= 0:
        raise ValueError('separation must be positive')
    tail_size = n - k
    if tail_size == 0 or head_amplitude == 0.0:
        return 0.0
    return head_amplitude * math.sqrt(k / tail_size) / separation


def laplace_tail_scale_for_separation(
    n: int,
    k: int,
    *,
    head_amplitude: float,
    separation: float,
) -> float:
    _validate_n_k(n, k)
    if k < 1:
        raise ValueError('k must be positive')
    if head_amplitude < 0:
        raise ValueError('head_amplitude must be non-negative')
    if separation <= 0:
        raise ValueError('separation must be positive')
    tail_size = n - k
    if tail_size == 0 or head_amplitude == 0.0:
        return 0.0
    return head_amplitude * math.sqrt(k / (2.0 * tail_size)) / separation


def student_t_tail_scale_for_separation(
    n: int,
    k: int,
    *,
    head_amplitude: float,
    separation: float,
    degrees_of_freedom: float,
) -> float:
    _validate_n_k(n, k)
    if k < 1:
        raise ValueError('k must be positive')
    if head_amplitude < 0:
        raise ValueError('head_amplitude must be non-negative')
    if separation <= 0:
        raise ValueError('separation must be positive')
    if degrees_of_freedom <= 2.0:
        raise ValueError('degrees_of_freedom must exceed 2 for variance-based scaling')
    tail_size = n - k
    if tail_size == 0 or head_amplitude == 0.0:
        return 0.0
    variance_factor = degrees_of_freedom / (degrees_of_freedom - 2.0)
    return head_amplitude * math.sqrt(k / (variance_factor * tail_size)) / separation


def gaussian_cloud_support_size(
    n: int,
    k: int,
    *,
    support_log_factor: float,
) -> int:
    _validate_n_k(n, k)
    if support_log_factor < 0.0 or not math.isfinite(support_log_factor):
        raise ValueError('support_log_factor must be finite and non-negative')
    if k == 0 or support_log_factor == 0.0:
        return 0
    return int(math.ceil(support_log_factor * k * math.log2(max(n, 2))))


def add_gaussian_noise_cloud_model(
    signal: SparseSignal,
    k: int,
    rng: np.random.Generator,
    *,
    noise_fraction: float = 0.15,
    noise_support_log_factor: float = 0.25,
) -> SparseSignal:
    if noise_fraction < 0.0 or not math.isfinite(noise_fraction):
        raise ValueError('noise_fraction must be finite and non-negative')
    support_size = gaussian_cloud_support_size(signal.n, k, support_log_factor=noise_support_log_factor)
    if noise_fraction == 0.0 or support_size == 0:
        return signal

    support_size = min(support_size, signal.n)
    if support_size == 0:
        return signal

    reference_tail_norm = signal.best_k_tail_norm(k)
    if reference_tail_norm == 0.0:
        return signal
    cloud_std = noise_fraction * reference_tail_norm / math.sqrt(support_size)
    if cloud_std == 0.0:
        return signal

    cloud_support = _sample_support(signal.n, support_size, rng)
    cloud_values = rng.normal(loc=0.0, scale=cloud_std, size=support_size)
    return SparseSignal(
        n=signal.n,
        support=np.concatenate([signal.support, cloud_support]),
        values=np.concatenate([signal.values, cloud_values]),
    )


def generate_compressible_two_block_gaussian_cloud_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_decay: float = 0.92,
    noise_fraction: float = 0.15,
    noise_support_log_factor: float = 0.25,
) -> SparseSignal:
    base_signal = generate_compressible_two_block_signal_model(
        n,
        k,
        rng,
        head_amplitude=head_amplitude,
        shoulder_ratio=shoulder_ratio,
        shoulder_decay=shoulder_decay,
    )
    return add_gaussian_noise_cloud_model(
        base_signal,
        k,
        rng,
        noise_fraction=noise_fraction,
        noise_support_log_factor=noise_support_log_factor,
    )


def generate_exact_sparse_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    amplitude_low: float = 1.0,
    amplitude_high: float = 2.0,
) -> np.ndarray:
    return generate_exact_sparse_signal_model(
        n,
        k,
        rng,
        amplitude_low=amplitude_low,
        amplitude_high=amplitude_high,
    ).to_dense()


def generate_exact_sparse_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    amplitude_low: float = 1.0,
    amplitude_high: float = 2.0,
) -> SparseSignal:
    _validate_n_k(n, k)
    support = _sample_support(n, k, rng)
    values = _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=amplitude_low,
        amplitude_high=amplitude_high,
    )
    return SparseSignal(n=n, support=support, values=values)


def generate_compressible_two_block_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_decay: float = 0.92,
) -> SparseSignal:
    _validate_n_k(n, k)
    if 2 * k > n:
        raise ValueError('compressible two-block signal requires 2k <= n')
    if head_amplitude <= 0:
        raise ValueError('head_amplitude must be positive')
    if not (0.0 < shoulder_ratio < 1.0):
        raise ValueError('shoulder_ratio must lie in (0, 1)')
    if not (0.0 < shoulder_decay < 1.0):
        raise ValueError('shoulder_decay must lie in (0, 1)')

    support = _sample_support(n, 2 * k, rng)
    head_support = support[:k]
    shoulder_support = support[k:]

    head_values = rng.choice(_SIGNS, size=k, replace=True) * head_amplitude
    shoulder_values = rng.choice(_SIGNS, size=k, replace=True) * head_amplitude * shoulder_ratio * np.power(shoulder_decay, np.arange(k, dtype=float))

    return SparseSignal(
        n=n,
        support=np.concatenate([head_support, shoulder_support]),
        values=np.concatenate([head_values, shoulder_values]),
    )


def generate_crowded_shoulder_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 6.0,
    shoulder_multiplier: float = 2.0,
    shoulder_gap: float = 0.75,
    shoulder_jitter: float = 0.15,
) -> SparseSignal:
    _validate_n_k(n, k)
    if head_amplitude <= 0:
        raise ValueError('head_amplitude must be positive')
    if shoulder_multiplier < 0 or shoulder_gap < 0 or shoulder_jitter < 0:
        raise ValueError('shoulder parameters must be non-negative')
    if k == 0:
        return SparseSignal(n=n, support=empty_index_array(n=n), values=np.array([], dtype=float))

    shoulder_count = min(n - k, int(math.ceil(shoulder_multiplier * k)))
    support = _sample_support(n, k + shoulder_count, rng)
    head_support = support[:k]
    shoulder_support = support[k:]

    head_values = _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=head_amplitude,
        amplitude_high=head_amplitude + 1.0,
    )
    if shoulder_count:
        shoulder_center = max(0.0, head_amplitude - shoulder_gap)
        shoulder_high = min(shoulder_center + shoulder_jitter, max(0.0, head_amplitude - 1e-6))
        shoulder_low = min(max(0.0, shoulder_center - shoulder_jitter), shoulder_high)
        shoulder_values = _sample_signed_amplitudes(
            rng,
            shoulder_count,
            amplitude_low=shoulder_low,
            amplitude_high=shoulder_high,
        )
    else:
        shoulder_values = np.array([], dtype=float)

    return SparseSignal(
        n=n,
        support=np.concatenate([head_support, shoulder_support]),
        values=np.concatenate([head_values, shoulder_values]),
    )


def generate_sparse_plus_gaussian_tail_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 5.0,
    tail_std: float = 0.05,
) -> np.ndarray:
    _validate_n_k(n, k)
    if head_amplitude < 0 or tail_std < 0:
        raise ValueError('head_amplitude and tail_std must be non-negative')
    vector = rng.normal(loc=0.0, scale=tail_std, size=n)
    support = _sample_support(n, k, rng)
    vector[support] += _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=head_amplitude,
        amplitude_high=head_amplitude + 1.0,
    )
    return vector


def generate_sparse_plus_laplace_tail_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 5.0,
    tail_scale: float = 0.05,
) -> np.ndarray:
    _validate_n_k(n, k)
    if head_amplitude < 0 or tail_scale < 0:
        raise ValueError('head_amplitude and tail_scale must be non-negative')
    vector = rng.laplace(loc=0.0, scale=tail_scale, size=n)
    support = _sample_support(n, k, rng)
    vector[support] += _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=head_amplitude,
        amplitude_high=head_amplitude + 1.0,
    )
    return vector


def generate_sparse_plus_student_t_tail_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 5.0,
    tail_scale: float = 0.05,
    degrees_of_freedom: float = 3.0,
) -> np.ndarray:
    _validate_n_k(n, k)
    if head_amplitude < 0 or tail_scale < 0:
        raise ValueError('head_amplitude and tail_scale must be non-negative')
    if degrees_of_freedom <= 0:
        raise ValueError('degrees_of_freedom must be positive')
    vector = tail_scale * rng.standard_t(df=degrees_of_freedom, size=n)
    support = _sample_support(n, k, rng)
    vector[support] += _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=head_amplitude,
        amplitude_high=head_amplitude + 1.0,
    )
    return vector


def generate_crowded_shoulder_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 6.0,
    shoulder_multiplier: float = 2.0,
    shoulder_gap: float = 0.75,
    shoulder_jitter: float = 0.15,
    background_std: float = 0.0,
) -> np.ndarray:
    _validate_n_k(n, k)
    if head_amplitude < 0:
        raise ValueError('head_amplitude must be non-negative')
    if shoulder_multiplier < 0 or shoulder_gap < 0 or shoulder_jitter < 0 or background_std < 0:
        raise ValueError('shoulder and background parameters must be non-negative')

    vector = np.zeros(n, dtype=float)
    if background_std > 0:
        vector += rng.normal(loc=0.0, scale=background_std, size=n)
    if k == 0:
        return vector

    shoulder_count = min(n - k, int(math.ceil(shoulder_multiplier * k)))
    support = _sample_support(n, k + shoulder_count, rng)
    head_support = support[:k]
    shoulder_support = support[k:]

    vector[head_support] += _sample_signed_amplitudes(
        rng,
        k,
        amplitude_low=head_amplitude,
        amplitude_high=head_amplitude + 1.0,
    )
    if shoulder_count:
        shoulder_center = max(0.0, head_amplitude - shoulder_gap)
        shoulder_high = min(shoulder_center + shoulder_jitter, max(0.0, head_amplitude - 1e-6))
        shoulder_low = min(max(0.0, shoulder_center - shoulder_jitter), shoulder_high)
        vector[shoulder_support] += _sample_signed_amplitudes(
            rng,
            shoulder_count,
            amplitude_low=shoulder_low,
            amplitude_high=shoulder_high,
        )
    return vector


# Warning: legacy dense helper for the reference benchmark path.
# Use generate_compressible_two_block_signal_model for sparse fast-tier experiments.
def generate_compressible_two_block_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_decay: float = 0.92,
    noise_fraction: float = 0.15,
) -> np.ndarray:
    sparse = generate_compressible_two_block_signal_model(
        n,
        k,
        rng,
        head_amplitude=head_amplitude,
        shoulder_ratio=shoulder_ratio,
        shoulder_decay=shoulder_decay,
    )
    if noise_fraction < 0:
        raise ValueError('noise_fraction must be non-negative')

    vector = sparse.to_dense()

    if noise_fraction > 0:
        shoulder_values = np.sort(np.abs(sparse.values))[:k]
        shoulder_norm = float(np.linalg.norm(shoulder_values))
        if shoulder_norm > 0:
            noise_std = noise_fraction * shoulder_norm / math.sqrt(n)
            vector += rng.normal(loc=0.0, scale=noise_std, size=n)

    return vector


def generate_underestimated_k_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    total_support_factor: int = 10,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_end_ratio: float = 0.25,
) -> SparseSignal:
    _validate_n_k(n, k)
    if total_support_factor < 2:
        raise ValueError('total_support_factor must be at least 2')
    support_size = total_support_factor * k
    if support_size > n:
        raise ValueError('underestimated-k signal requires total_support_factor * k <= n')
    if head_amplitude <= 0:
        raise ValueError('head_amplitude must be positive')
    if not (0.0 < shoulder_end_ratio < shoulder_ratio < 1.0):
        raise ValueError('require 0 < shoulder_end_ratio < shoulder_ratio < 1')

    support = _sample_support(n, support_size, rng)
    head_support = support[:k]
    shoulder_support = support[k:]

    head_values = rng.choice(_SIGNS, size=k, replace=True) * head_amplitude

    shoulder_count = support_size - k
    if shoulder_count:
        shoulder_signs = rng.choice(_SIGNS, size=shoulder_count, replace=True)
        if shoulder_count == 1:
            shoulder_magnitudes = np.array([head_amplitude * shoulder_ratio], dtype=float)
        else:
            endpoint_ratio = shoulder_end_ratio / shoulder_ratio
            decay = endpoint_ratio ** (1.0 / (shoulder_count - 1))
            shoulder_magnitudes = head_amplitude * shoulder_ratio * np.power(decay, np.arange(shoulder_count, dtype=float))
        shoulder_values = shoulder_signs * shoulder_magnitudes
    else:
        shoulder_values = np.array([], dtype=float)

    return SparseSignal(
        n=n,
        support=np.concatenate([head_support, shoulder_support]),
        values=np.concatenate([head_values, shoulder_values]),
    )


def generate_underestimated_k_flat_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    total_support_factor: int = 10,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
) -> SparseSignal:
    _validate_n_k(n, k)
    if total_support_factor < 2:
        raise ValueError('total_support_factor must be at least 2')
    support_size = total_support_factor * k
    if support_size > n:
        raise ValueError('underestimated-k flat signal requires total_support_factor * k <= n')
    if head_amplitude <= 0:
        raise ValueError('head_amplitude must be positive')
    if not (0.0 < shoulder_ratio < 1.0):
        raise ValueError('shoulder_ratio must lie in (0, 1)')

    support = _sample_support(n, support_size, rng)
    head_support = support[:k]
    shoulder_support = support[k:]
    head_values = rng.choice(_SIGNS, size=k, replace=True) * head_amplitude
    shoulder_values = rng.choice(_SIGNS, size=support_size - k, replace=True) * head_amplitude * shoulder_ratio

    return SparseSignal(
        n=n,
        support=np.concatenate([head_support, shoulder_support]),
        values=np.concatenate([head_values, shoulder_values]),
    )


def generate_multiscale_block_signal_model(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    total_support_factor: int = 4,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_end_ratio: float = 0.25,
) -> SparseSignal:
    _validate_n_k(n, k)
    if total_support_factor < 2:
        raise ValueError('total_support_factor must be at least 2')
    support_size = total_support_factor * k
    if support_size > n:
        raise ValueError('multiscale block signal requires total_support_factor * k <= n')
    if head_amplitude <= 0:
        raise ValueError('head_amplitude must be positive')
    if not (0.0 < shoulder_end_ratio <= shoulder_ratio < 1.0):
        raise ValueError('require 0 < shoulder_end_ratio <= shoulder_ratio < 1')

    support = _sample_support(n, support_size, rng)
    blocks = [support[start:start + k] for start in range(0, support_size, k)]
    values: list[np.ndarray] = [rng.choice(_SIGNS, size=k, replace=True) * head_amplitude]

    shoulder_block_count = len(blocks) - 1
    if shoulder_block_count == 1:
        magnitudes = np.array([head_amplitude * shoulder_ratio], dtype=float)
    elif shoulder_block_count > 1:
        endpoint_ratio = shoulder_end_ratio / shoulder_ratio
        decay = endpoint_ratio ** (1.0 / (shoulder_block_count - 1))
        magnitudes = head_amplitude * shoulder_ratio * np.power(decay, np.arange(shoulder_block_count, dtype=float))
    else:
        magnitudes = np.array([], dtype=float)

    for magnitude in magnitudes.tolist():
        values.append(rng.choice(_SIGNS, size=k, replace=True) * magnitude)

    return SparseSignal(
        n=n,
        support=np.concatenate(blocks),
        values=np.concatenate(values),
    )


# Warning: legacy dense helper for the reference benchmark path.
# Use generate_underestimated_k_signal_model for sparse fast-tier experiments.
def generate_underestimated_k_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    total_support_factor: int = 10,
    head_amplitude: float = 1.0,
    shoulder_ratio: float = 0.8,
    shoulder_end_ratio: float = 0.25,
    noise_fraction: float = 0.15,
) -> np.ndarray:
    sparse = generate_underestimated_k_signal_model(
        n,
        k,
        rng,
        total_support_factor=total_support_factor,
        head_amplitude=head_amplitude,
        shoulder_ratio=shoulder_ratio,
        shoulder_end_ratio=shoulder_end_ratio,
    )
    if noise_fraction < 0:
        raise ValueError('noise_fraction must be non-negative')

    vector = sparse.to_dense()

    if noise_fraction > 0 and sparse.values.size > k:
        shoulder_values = np.sort(np.abs(sparse.values))[: sparse.values.size - k]
        shoulder_norm = float(np.linalg.norm(shoulder_values))
        if shoulder_norm > 0:
            noise_std = noise_fraction * shoulder_norm / math.sqrt(n)
            vector += rng.normal(loc=0.0, scale=noise_std, size=n)

    return vector


def generate_power_law_signal(
    n: int,
    *,
    alpha: float = 1.2,
    scale: float = 1.0,
    alternating_signs: bool = True,
) -> np.ndarray:
    if n < 1:
        raise ValueError('n must be positive')
    coordinates = np.arange(1, n + 1, dtype=float)
    values = scale * coordinates ** (-alpha)
    if alternating_signs:
        values[1::2] *= -1.0
    return values
