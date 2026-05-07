from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hash_utils import hash_to_normal, hash_to_uniform
from .indexing import as_index_array, validate_index_range

_INT64_INFO = np.iinfo(np.int64)
_TAIL_ESTIMATION_MODELS = {'default', 'alpha-calibrated', 'alpha-hit-calibrated'}
_TAIL_ESTIMATION_MODEL_ALIASES = {'legacy': 'default'}


def normalize_tail_estimation_model(model: str) -> str:
    normalized = _TAIL_ESTIMATION_MODEL_ALIASES.get(model, model)
    if normalized not in _TAIL_ESTIMATION_MODELS:
        raise ValueError(
            f'unsupported tail estimation model {model!r}; '
            f'expected one of {sorted(_TAIL_ESTIMATION_MODELS)!r}'
        )
    return normalized


@dataclass(frozen=True)
class TailEstimatorMeasurement:
    values: np.ndarray

    def __post_init__(self) -> None:
        array = np.asarray(self.values, dtype=float)
        if array.ndim != 1:
            raise ValueError('tail-estimator measurements must be one-dimensional')
        object.__setattr__(self, 'values', array)

    def __add__(self, other: 'TailEstimatorMeasurement') -> 'TailEstimatorMeasurement':
        if self.values.shape != other.values.shape:
            raise ValueError('tail-estimator measurements must have matching shapes')
        return TailEstimatorMeasurement(self.values + other.values)


@dataclass(frozen=True)
class TailEstimatorPlan:
    n: int
    k: int
    alpha_sample: float
    c0: int
    repetitions: int
    mask_seeds: np.ndarray
    weight_seeds_a: np.ndarray
    weight_seeds_b: np.ndarray
    estimation_model: str = 'default'
    masks: np.ndarray | None = field(default=None, repr=False, compare=False)
    weights: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.n < 1 or self.k < 1:
            raise ValueError('n and k must be positive')
        if self.alpha_sample <= 0:
            raise ValueError('alpha_sample must be positive')
        if self.c0 < 1:
            raise ValueError('c0 must be positive')
        if self.repetitions < 1:
            raise ValueError('repetitions must be positive')
        object.__setattr__(self, 'estimation_model', normalize_tail_estimation_model(self.estimation_model))

        mask_seeds = np.asarray(self.mask_seeds, dtype=np.uint64)
        weight_seeds_a = np.asarray(self.weight_seeds_a, dtype=np.uint64)
        weight_seeds_b = np.asarray(self.weight_seeds_b, dtype=np.uint64)
        if mask_seeds.shape != (self.repetitions,):
            raise ValueError('mask seed array has incompatible shape')
        if weight_seeds_a.shape != (self.repetitions,):
            raise ValueError('weight seed array A has incompatible shape')
        if weight_seeds_b.shape != (self.repetitions,):
            raise ValueError('weight seed array B has incompatible shape')
        object.__setattr__(self, 'mask_seeds', mask_seeds)
        object.__setattr__(self, 'weight_seeds_a', weight_seeds_a)
        object.__setattr__(self, 'weight_seeds_b', weight_seeds_b)

        if (self.masks is None) != (self.weights is None):
            raise ValueError('masks and weights must either both be present or both be absent')
        if self.masks is not None:
            masks = np.asarray(self.masks, dtype=bool)
            weights = np.asarray(self.weights, dtype=float)
            if masks.shape != (self.repetitions, self.n):
                raise ValueError('mask matrix has incompatible shape')
            if weights.shape != (self.repetitions, self.n):
                raise ValueError('weight matrix has incompatible shape')
            object.__setattr__(self, 'masks', masks)
            object.__setattr__(self, 'weights', weights)

    @property
    def is_materialized(self) -> bool:
        return self.masks is not None

    def _mask_row(self, repetition: int, indices: np.ndarray) -> np.ndarray:
        if self.masks is not None:
            return self.masks[repetition, indices]
        return hash_to_uniform(self.mask_seeds[repetition], indices) < self.sample_probability

    def _weight_row(self, repetition: int, indices: np.ndarray) -> np.ndarray:
        if self.weights is not None:
            return self.weights[repetition, indices]
        return hash_to_normal(self.weight_seeds_a[repetition], self.weight_seeds_b[repetition], indices)

    @property
    def sample_probability(self) -> float:
        return min(1.0, 1.0 / (self.alpha_sample * self.k))

    def estimate_scale_factor(self) -> float:
        if self.estimation_model == 'default':
            return 1.0

        if self.estimation_model == 'alpha-calibrated':
            return float(self.alpha_sample)

        hit_probability = max(self.block_hit_probability(), np.finfo(float).tiny)
        return float(self.alpha_sample / hit_probability)

    @classmethod
    def random(
        cls,
        n: int,
        k: int,
        alpha_sample: float,
        c0: int,
        repetitions: int,
        rng: np.random.Generator,
        *,
        estimation_model: str = 'default',
        materialize_tables: bool = False,
    ) -> 'TailEstimatorPlan':
        mask_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=repetitions, dtype=np.uint64)
        weight_seeds_a = rng.integers(0, np.iinfo(np.uint64).max, size=repetitions, dtype=np.uint64)
        weight_seeds_b = rng.integers(0, np.iinfo(np.uint64).max, size=repetitions, dtype=np.uint64)

        masks: np.ndarray | None
        weights: np.ndarray | None
        if materialize_tables:
            if n > _INT64_INFO.max:
                raise OverflowError('materialized tail-estimator tables require n <= 2**63 - 1')
            indices = np.arange(n, dtype=np.int64)
            sample_probability = min(1.0, 1.0 / (alpha_sample * k))
            masks = np.zeros((repetitions, n), dtype=bool)
            weights = np.zeros((repetitions, n), dtype=float)
            for repetition in range(repetitions):
                masks[repetition] = hash_to_uniform(mask_seeds[repetition], indices) < sample_probability
                weights[repetition] = hash_to_normal(weight_seeds_a[repetition], weight_seeds_b[repetition], indices)
        else:
            masks = None
            weights = None

        return cls(
            n=n,
            k=k,
            alpha_sample=alpha_sample,
            c0=c0,
            repetitions=repetitions,
            mask_seeds=mask_seeds,
            weight_seeds_a=weight_seeds_a,
            weight_seeds_b=weight_seeds_b,
            estimation_model=estimation_model,
            masks=masks,
            weights=weights,
        )

    def measure(self, vector: np.ndarray) -> TailEstimatorMeasurement:
        values = np.asarray(vector, dtype=float)
        if values.shape != (self.n,):
            raise ValueError(f'expected a vector of shape {(self.n,)}, got {values.shape}')
        if self.n > _INT64_INFO.max:
            raise OverflowError('dense tail estimation requires n <= 2**63 - 1; use measure_sparse instead')
        indices = np.arange(self.n, dtype=np.int64)
        measurements = np.zeros(self.repetitions, dtype=float)
        for repetition in range(self.repetitions):
            measurements[repetition] = float(np.sum(self._weight_row(repetition, indices) * self._mask_row(repetition, indices) * values))
        return TailEstimatorMeasurement(measurements)

    def measure_sparse(self, support: np.ndarray, values: np.ndarray) -> TailEstimatorMeasurement:
        indices = as_index_array(support, n=self.n)
        amplitudes = np.asarray(values, dtype=float)
        if indices.ndim != 1 or amplitudes.ndim != 1:
            raise ValueError('support and values must be one-dimensional')
        if indices.shape != amplitudes.shape:
            raise ValueError('support and values must have matching shapes')
        validate_index_range(indices, self.n, error_message='sparse support index out of range')
        if indices.size == 0:
            return TailEstimatorMeasurement(np.zeros(self.repetitions, dtype=float))
        measurements = np.zeros(self.repetitions, dtype=float)
        for repetition in range(self.repetitions):
            sampled = self._weight_row(repetition, indices) * self._mask_row(repetition, indices)
            measurements[repetition] = float(sampled @ amplitudes)
        return TailEstimatorMeasurement(measurements)

    def estimate_per_k_from_measurement(self, measurement: TailEstimatorMeasurement) -> float:
        raw_median = float(np.median(np.abs(measurement.values) ** 2))
        return float(self.estimate_scale_factor() * raw_median)

    def estimate_total_from_measurement(self, measurement: TailEstimatorMeasurement) -> float:
        return float(self.k * self.estimate_per_k_from_measurement(measurement))

    def block_hit_probability(self) -> float:
        return float(1.0 - (1.0 - self.sample_probability) ** (self.c0 * self.k))
