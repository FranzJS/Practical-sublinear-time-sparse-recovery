from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from .coding import BalancedCodebook, StructuredBalancedCodebook, ensure_even_length, structured_signature_length, top_half_indicator
from .count_sketch import CountSketchMeasurement, CountSketchPlan
from .hash_utils import hash_to_bucket, hash_to_sign
from .indexing import as_index_array, as_numpy_indexer, empty_index_array, validate_index_range
from .signals import SparseSignal
from .tail_estimation import TailEstimatorMeasurement, TailEstimatorPlan, normalize_tail_estimation_model

_INTP_INFO = np.iinfo(np.intp)


@dataclass(frozen=True)
class Fischer2025Parameters:
    """Tunable parameters for the practical Fischer2025 reference implementation.

    This implementation uses:
    - a random balanced codebook instead of a theorem-faithful linear-time code,
    - an offline explicit-vector sketch builder,
    - `log2(n)` as the signature-length scale when translating `alpha_signature * log n`.
    """

    n: int
    k: int
    epsilon: float
    d_hash: int = 3
    coding_scheme: str = 'random-balanced'
    alpha_bucket: float = 16.0
    alpha_signature: float = 32.0
    structured_redundancy_factor: float = 2.5
    structured_min_symbol_errors: int = 2
    structured_min_inner_distance: int = 4
    alpha_count_sketch: float = 8.0
    count_sketch_depth: int = 7
    theta_accept: float = 0.5
    beta_output: float = 3.0
    alpha_sample: float = 64.0
    c0: int = 128
    tail_estimation_model: str = 'default'
    tail_repetitions: int = 9
    decode_max_distance_fraction: float = 0.25
    compute_code_distance_diagnostics: bool = True

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError('n must be positive')
        if self.k < 1 or self.k > self.n:
            raise ValueError('k must lie in [1, n]')
        if not (0.0 < self.epsilon <= 1.0):
            raise ValueError('epsilon must lie in (0, 1]')
        if self.d_hash < 1:
            raise ValueError('d_hash must be positive')
        if self.coding_scheme not in {'random-balanced', 'structured-balanced'}:
            raise ValueError("coding_scheme must be 'random-balanced' or 'structured-balanced'")
        if self.alpha_bucket <= 0 or self.alpha_signature <= 0 or self.alpha_count_sketch <= 0:
            raise ValueError('alpha parameters must be positive')
        if self.structured_redundancy_factor <= 1.0:
            raise ValueError('structured_redundancy_factor must exceed 1')
        if self.structured_min_symbol_errors < 1:
            raise ValueError('structured_min_symbol_errors must be positive')
        if self.structured_min_inner_distance < 2:
            raise ValueError('structured_min_inner_distance must be at least 2')
        if self.count_sketch_depth < 1:
            raise ValueError('count_sketch_depth must be positive')
        if self.theta_accept < 0:
            raise ValueError('theta_accept must be non-negative')
        if self.beta_output <= 0:
            raise ValueError('beta_output must be positive')
        if self.alpha_sample <= 0:
            raise ValueError('alpha_sample must be positive')
        if self.c0 < 1:
            raise ValueError('c0 must be positive')
        object.__setattr__(self, 'tail_estimation_model', normalize_tail_estimation_model(self.tail_estimation_model))
        if self.tail_repetitions < 1:
            raise ValueError('tail_repetitions must be positive')
        if self.decode_max_distance_fraction <= 0 or self.decode_max_distance_fraction > 0.5:
            raise ValueError('decode_max_distance_fraction must lie in (0, 0.5]')

    @property
    def bucket_count(self) -> int:
        return max(self.d_hash, math.ceil(self.alpha_bucket * self.k / self.epsilon))

    @property
    def signature_length(self) -> int:
        if self.coding_scheme == 'structured-balanced':
            return structured_signature_length(
                self.n,
                redundancy_factor=self.structured_redundancy_factor,
                min_symbol_errors=self.structured_min_symbol_errors,
                min_inner_distance=self.structured_min_inner_distance,
            )
        raw = math.ceil(self.alpha_signature * math.log2(max(self.n, 2)))
        return ensure_even_length(raw)

    @property
    def count_sketch_width(self) -> int:
        return max(1, math.ceil(self.alpha_count_sketch * self.k / self.epsilon))

    @property
    def output_cap(self) -> int:
        return max(1, math.ceil(self.beta_output * self.k))

    def as_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


@dataclass(frozen=True)
class Fischer2025Measurement:
    tail_measurement: TailEstimatorMeasurement
    count_sketch_measurement: CountSketchMeasurement
    bucket_table: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, 'bucket_table', np.asarray(self.bucket_table, dtype=float))
        if self.bucket_table.ndim != 2:
            raise ValueError('bucket_table must be a matrix')

    def __add__(self, other: 'Fischer2025Measurement') -> 'Fischer2025Measurement':
        if self.bucket_table.shape != other.bucket_table.shape:
            raise ValueError('bucket tables must have matching shapes')
        return Fischer2025Measurement(
            tail_measurement=self.tail_measurement + other.tail_measurement,
            count_sketch_measurement=self.count_sketch_measurement + other.count_sketch_measurement,
            bucket_table=self.bucket_table + other.bucket_table,
        )


@dataclass(frozen=True)
class RecoveryDiagnostics:
    tail_estimate_per_k: float
    tail_estimate_total: float
    acceptance_threshold: float
    tail_estimation_model: str
    bucket_pops: int
    accepted_candidates: int
    invalid_decodes: int
    duplicate_candidates: int
    below_threshold: int
    count_sketch_queries: int
    max_queue_size: int
    coding_scheme: str
    codebook_min_distance: int | None
    tail_block_hit_probability: float


@dataclass(frozen=True)
class RecoveryResult:
    signal_length: int
    support: np.ndarray
    values: np.ndarray
    candidate_support: np.ndarray
    candidate_values: np.ndarray
    diagnostics: RecoveryDiagnostics

    def __post_init__(self) -> None:
        object.__setattr__(self, 'support', as_index_array(self.support, n=self.signal_length))
        object.__setattr__(self, 'values', np.asarray(self.values, dtype=float))
        object.__setattr__(self, 'candidate_support', as_index_array(self.candidate_support, n=self.signal_length))
        object.__setattr__(self, 'candidate_values', np.asarray(self.candidate_values, dtype=float))
        if self.support.shape != self.values.shape:
            raise ValueError('support and values must have matching shapes')
        if self.candidate_support.shape != self.candidate_values.shape:
            raise ValueError('candidate support and values must have matching shapes')

    def to_dense(self, length: int | None = None) -> np.ndarray:
        target_length = self.signal_length if length is None else length
        if target_length > _INTP_INFO.max:
            raise OverflowError('dense materialization requires length <= platform pointer width; use sparse support/value access instead')
        dense = np.zeros(target_length, dtype=float)
        dense[as_numpy_indexer(self.support)] = self.values
        return dense


@dataclass(frozen=True)
class Fischer2025Plan:
    params: Fischer2025Parameters
    codebook: BalancedCodebook | StructuredBalancedCodebook
    count_sketch: CountSketchPlan
    tail_estimator: TailEstimatorPlan
    seed: int
    bucket_seeds: np.ndarray
    sigma_seeds: np.ndarray

    def __post_init__(self) -> None:
        bucket_seeds = np.asarray(self.bucket_seeds, dtype=np.uint64)
        sigma_seeds = np.asarray(self.sigma_seeds, dtype=np.uint64)
        if bucket_seeds.shape != (self.params.d_hash,):
            raise ValueError('bucket seed array has incompatible shape')
        if sigma_seeds.shape != (self.params.signature_length,):
            raise ValueError('sigma seed array has incompatible shape')
        object.__setattr__(self, 'bucket_seeds', bucket_seeds)
        object.__setattr__(self, 'sigma_seeds', sigma_seeds)

    @classmethod
    def random(cls, params: Fischer2025Parameters, seed: int) -> 'Fischer2025Plan':
        seed_sequence = np.random.SeedSequence(seed)
        rng_buckets, rng_sigma, rng_code, rng_cs, rng_tail = [np.random.default_rng(seq) for seq in seed_sequence.spawn(5)]

        if params.bucket_count < params.d_hash:
            raise ValueError('bucket_count must be at least d_hash')

        bucket_seeds = rng_buckets.integers(0, np.iinfo(np.uint64).max, size=params.d_hash, dtype=np.uint64)
        sigma_seeds = rng_sigma.integers(0, np.iinfo(np.uint64).max, size=params.signature_length, dtype=np.uint64)

        if params.coding_scheme == 'structured-balanced':
            codebook = StructuredBalancedCodebook.build(
                size=params.n,
                max_decode_fraction=params.decode_max_distance_fraction,
                redundancy_factor=params.structured_redundancy_factor,
                min_symbol_errors=params.structured_min_symbol_errors,
                min_inner_distance=params.structured_min_inner_distance,
                compute_min_distance=params.compute_code_distance_diagnostics,
                materialize_codewords=False,
            )
        else:
            codebook = BalancedCodebook.random(
                size=params.n,
                length=params.signature_length,
                rng=rng_code,
                max_decode_fraction=params.decode_max_distance_fraction,
                compute_min_distance=params.compute_code_distance_diagnostics,
            )

        count_sketch = CountSketchPlan.random(
            n=params.n,
            width=params.count_sketch_width,
            depth=params.count_sketch_depth,
            rng=rng_cs,
        )
        tail_estimator = TailEstimatorPlan.random(
            n=params.n,
            k=params.k,
            alpha_sample=params.alpha_sample,
            c0=params.c0,
            repetitions=params.tail_repetitions,
            rng=rng_tail,
            estimation_model=params.tail_estimation_model,
        )

        return cls(
            params=params,
            codebook=codebook,
            count_sketch=count_sketch,
            tail_estimator=tail_estimator,
            seed=seed,
            bucket_seeds=bucket_seeds,
            sigma_seeds=sigma_seeds,
        )

    def _bucket_indices_for_index(self, index: int) -> np.ndarray:
        seen: set[int] = set()
        buckets = np.empty(self.params.d_hash, dtype=np.int64)
        for slot in range(self.params.d_hash):
            attempt = 0
            while True:
                candidate = int(hash_to_bucket(self.bucket_seeds[slot], index, self.params.bucket_count, stream=attempt))
                if candidate not in seen:
                    seen.add(candidate)
                    buckets[slot] = candidate
                    break
                attempt += 1
        return np.sort(buckets)

    def _signed_codeword(self, index: int) -> np.ndarray:
        signs = hash_to_sign(self.sigma_seeds, index)
        return np.where(self.codebook.codeword(index), signs, 0).astype(np.int8, copy=False)

    def measure(self, vector: np.ndarray) -> Fischer2025Measurement:
        values = np.asarray(vector, dtype=float)
        if values.shape != (self.params.n,):
            raise ValueError(f'expected a vector of shape {(self.params.n,)}, got {values.shape}')
        support = as_index_array(np.flatnonzero(values), n=self.params.n)
        return self.measure_sparse(support, values[as_numpy_indexer(support)])

    def measure_sparse(self, support: np.ndarray, values: np.ndarray) -> Fischer2025Measurement:
        indices = as_index_array(support, n=self.params.n)
        amplitudes = np.asarray(values, dtype=float)
        if indices.ndim != 1 or amplitudes.ndim != 1:
            raise ValueError('support and values must be one-dimensional')
        if indices.shape != amplitudes.shape:
            raise ValueError('support and values must have matching shapes')
        validate_index_range(indices, self.params.n, error_message='sparse support index out of range')

        tail_measurement = self.tail_estimator.measure_sparse(indices, amplitudes)
        count_sketch_measurement = self.count_sketch.measure_sparse(indices, amplitudes)

        bucket_table = np.zeros((self.params.bucket_count, self.params.signature_length), dtype=float)
        for index, amplitude in zip(indices.tolist(), amplitudes.tolist(), strict=True):
            signature = self._signed_codeword(int(index))
            scaled_signature = float(amplitude) * signature
            for bucket in self._bucket_indices_for_index(int(index)):
                bucket_table[bucket] += scaled_signature

        return Fischer2025Measurement(
            tail_measurement=tail_measurement,
            count_sketch_measurement=count_sketch_measurement,
            bucket_table=bucket_table,
        )

    def measure_signal(self, signal: np.ndarray | SparseSignal) -> Fischer2025Measurement:
        if isinstance(signal, SparseSignal):
            if signal.n != self.params.n:
                raise ValueError(f'expected sparse signal length {self.params.n}, got {signal.n}')
            return self.measure_sparse(signal.support, signal.values)
        return self.measure(signal)

    def recover(self, measurement: Fischer2025Measurement) -> RecoveryResult:
        tail_per_k = self.tail_estimator.estimate_per_k_from_measurement(measurement.tail_measurement)
        tail_total = self.tail_estimator.estimate_total_from_measurement(measurement.tail_measurement)
        threshold = self.params.theta_accept * (self.params.epsilon / self.params.k) * tail_total

        residual = measurement.bucket_table.copy()
        queue: deque[int] = deque(range(self.params.bucket_count))
        max_queue_size = len(queue)

        cached: dict[int, float] = {}
        recovered: set[int] = set()

        candidate_support: list[int] = []
        candidate_values: list[float] = []
        bucket_pops = 0
        accepted_candidates = 0
        invalid_decodes = 0
        duplicate_candidates = 0
        below_threshold = 0
        count_sketch_queries = 0

        while queue:
            max_queue_size = max(max_queue_size, len(queue))
            bucket = queue.popleft()
            bucket_pops += 1
            bits = top_half_indicator(residual[bucket])
            decoded = self.codebook.decode(bits)
            if decoded.index is None:
                invalid_decodes += 1
                continue

            index = decoded.index
            if index not in cached:
                cached[index] = float(self.count_sketch.query(measurement.count_sketch_measurement, index))
                count_sketch_queries += 1
            value = cached[index]

            if index in recovered:
                duplicate_candidates += 1
                continue
            if value * value < threshold:
                below_threshold += 1
                continue

            recovered.add(index)
            candidate_support.append(index)
            candidate_values.append(value)
            accepted_candidates += 1

            signature = self._signed_codeword(index)
            for target_bucket in self._bucket_indices_for_index(index):
                queue.append(int(target_bucket))
                residual[target_bucket] -= signature * value

        if candidate_support:
            candidates = as_index_array(candidate_support, n=self.params.n)
            estimates = np.asarray(candidate_values, dtype=float)
            order = np.argsort(-np.abs(estimates), kind='stable')
            keep = order[: min(self.params.output_cap, len(order))]
            support = candidates[keep]
            values = estimates[keep]
        else:
            candidates = empty_index_array(n=self.params.n)
            estimates = np.array([], dtype=float)
            support = candidates
            values = estimates

        diagnostics = RecoveryDiagnostics(
            tail_estimate_per_k=tail_per_k,
            tail_estimate_total=tail_total,
            acceptance_threshold=threshold,
            tail_estimation_model=self.params.tail_estimation_model,
            bucket_pops=bucket_pops,
            accepted_candidates=accepted_candidates,
            invalid_decodes=invalid_decodes,
            duplicate_candidates=duplicate_candidates,
            below_threshold=below_threshold,
            count_sketch_queries=count_sketch_queries,
            max_queue_size=max_queue_size,
            coding_scheme=self.params.coding_scheme,
            codebook_min_distance=self.codebook.min_distance,
            tail_block_hit_probability=self.tail_estimator.block_hit_probability(),
        )
        return RecoveryResult(
            signal_length=self.params.n,
            support=support,
            values=values,
            candidate_support=candidates,
            candidate_values=estimates,
            diagnostics=diagnostics,
        )

    def measure_and_recover(self, vector: np.ndarray) -> RecoveryResult:
        return self.recover(self.measure(vector))

    def measure_and_recover_signal(self, signal: np.ndarray | SparseSignal) -> RecoveryResult:
        return self.recover(self.measure_signal(signal))
