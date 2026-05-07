from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hash_utils import hash_to_bucket, hash_to_sign
from .indexing import as_index_array, validate_index_range

_INT64_INFO = np.iinfo(np.int64)


@dataclass(frozen=True)
class CountSketchMeasurement:
    table: np.ndarray

    def __post_init__(self) -> None:
        if self.table.ndim != 2:
            raise ValueError('Count-Sketch tables must be matrices')
        object.__setattr__(self, 'table', np.asarray(self.table, dtype=float))

    def __add__(self, other: 'CountSketchMeasurement') -> 'CountSketchMeasurement':
        if self.table.shape != other.table.shape:
            raise ValueError('Count-Sketch tables must have matching shapes')
        return CountSketchMeasurement(self.table + other.table)


@dataclass(frozen=True)
class CountSketchPlan:
    n: int
    width: int
    depth: int
    bucket_seeds: np.ndarray
    sign_seeds: np.ndarray
    buckets: np.ndarray | None = field(default=None, repr=False, compare=False)
    signs: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.width < 1 or self.depth < 1:
            raise ValueError('width and depth must be positive')
        bucket_seeds = np.asarray(self.bucket_seeds, dtype=np.uint64)
        sign_seeds = np.asarray(self.sign_seeds, dtype=np.uint64)
        if bucket_seeds.shape != (self.depth,):
            raise ValueError('bucket seed array has incompatible shape')
        if sign_seeds.shape != (self.depth,):
            raise ValueError('sign seed array has incompatible shape')
        object.__setattr__(self, 'bucket_seeds', bucket_seeds)
        object.__setattr__(self, 'sign_seeds', sign_seeds)

        if (self.buckets is None) != (self.signs is None):
            raise ValueError('buckets and signs must either both be present or both be absent')
        if self.buckets is not None:
            buckets = np.asarray(self.buckets, dtype=np.int64)
            signs = np.asarray(self.signs, dtype=np.int8)
            if buckets.shape != (self.depth, self.n):
                raise ValueError('bucket table has incompatible shape')
            if signs.shape != (self.depth, self.n):
                raise ValueError('sign table has incompatible shape')
            object.__setattr__(self, 'buckets', buckets)
            object.__setattr__(self, 'signs', signs)

    @property
    def is_materialized(self) -> bool:
        return self.buckets is not None

    def _bucket_row(self, row: int, indices: np.ndarray) -> np.ndarray:
        if self.buckets is not None:
            return self.buckets[row, indices]
        return hash_to_bucket(self.bucket_seeds[row], indices, self.width)

    def _sign_row(self, row: int, indices: np.ndarray) -> np.ndarray:
        if self.signs is not None:
            return self.signs[row, indices]
        return hash_to_sign(self.sign_seeds[row], indices)

    @classmethod
    def random(
        cls,
        n: int,
        width: int,
        depth: int,
        rng: np.random.Generator,
        *,
        materialize_tables: bool = False,
    ) -> 'CountSketchPlan':
        if n < 1:
            raise ValueError('n must be positive')
        if width < 1 or depth < 1:
            raise ValueError('width and depth must be positive')
        bucket_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=depth, dtype=np.uint64)
        sign_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=depth, dtype=np.uint64)

        buckets: np.ndarray | None
        signs: np.ndarray | None
        if materialize_tables:
            if n > _INT64_INFO.max:
                raise OverflowError('materialized Count-Sketch tables require n <= 2**63 - 1')
            indices = np.arange(n, dtype=np.int64)
            buckets = np.zeros((depth, n), dtype=np.int64)
            signs = np.zeros((depth, n), dtype=np.int8)
            for row in range(depth):
                buckets[row] = hash_to_bucket(bucket_seeds[row], indices, width)
                signs[row] = hash_to_sign(sign_seeds[row], indices)
        else:
            buckets = None
            signs = None

        return cls(
            n=n,
            width=width,
            depth=depth,
            bucket_seeds=bucket_seeds,
            sign_seeds=sign_seeds,
            buckets=buckets,
            signs=signs,
        )

    def measure(self, vector: np.ndarray) -> CountSketchMeasurement:
        values = np.asarray(vector, dtype=float)
        if values.shape != (self.n,):
            raise ValueError(f'expected a vector of shape {(self.n,)}, got {values.shape}')
        if self.n > _INT64_INFO.max:
            raise OverflowError('dense Count-Sketch measurement requires n <= 2**63 - 1; use measure_sparse instead')
        table = np.zeros((self.depth, self.width), dtype=float)
        indices = np.arange(self.n, dtype=np.int64)
        for row in range(self.depth):
            np.add.at(table[row], self._bucket_row(row, indices), self._sign_row(row, indices) * values)
        return CountSketchMeasurement(table=table)

    def measure_sparse(self, support: np.ndarray, values: np.ndarray) -> CountSketchMeasurement:
        indices = as_index_array(support, n=self.n)
        amplitudes = np.asarray(values, dtype=float)
        if indices.ndim != 1 or amplitudes.ndim != 1:
            raise ValueError('support and values must be one-dimensional')
        if indices.shape != amplitudes.shape:
            raise ValueError('support and values must have matching shapes')
        validate_index_range(indices, self.n, error_message='sparse support index out of range')

        table = np.zeros((self.depth, self.width), dtype=float)
        if indices.size == 0:
            return CountSketchMeasurement(table=table)

        for row in range(self.depth):
            np.add.at(table[row], self._bucket_row(row, indices), self._sign_row(row, indices) * amplitudes)
        return CountSketchMeasurement(table=table)

    def query(self, measurement: CountSketchMeasurement, index: int | np.ndarray) -> float | np.ndarray:
        indices = as_index_array(index, n=self.n)
        flat = indices.reshape(-1)
        if flat.size == 0:
            return np.array([], dtype=float)
        validate_index_range(flat, self.n, error_message='query index out of range')

        estimates = np.zeros((self.depth, flat.size), dtype=float)
        for row in range(self.depth):
            buckets = self._bucket_row(row, flat)
            signs = self._sign_row(row, flat)
            estimates[row] = measurement.table[row, buckets] * signs
        medians = np.median(estimates, axis=0)
        if indices.ndim == 0:
            return float(medians[0])
        return medians.reshape(indices.shape)
