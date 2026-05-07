from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .signals import SparseSignal, _INT64_INFO, _sample_support

_SIGNS = np.array([-1.0, 1.0], dtype=float)
CALIBRATION_SAMPLE_COUNT = 100
DEFAULT_ACTIVE_SET_MULTIPLIER = 50
DENSE_GAUSSIAN_NOISE = 'dense-gaussian'
DENSE_STUDENT_T_NOISE = 'dense-student-t'
SPARSE_PARETO_IMPULSES_NOISE = 'sparse-pareto-impulses'
POWER_LAW_TAIL_FAMILY = 'c1-power-law-tail'
NEAR_THRESHOLD_DECOY_FAMILY = 'c2-near-threshold-decoy'
MULTISCALE_DYADIC_TAIL_FAMILY = 'c3-multiscale-dyadic-tail'
HEAVY_TAIL_SHOULDER_FAMILY = 'h1-heavy-tail-shoulder-guard-dust'
EXPONENTIAL_PROFILE_FAMILY = 'g1-exponential-profile'
POWER_LAW_PROFILE_FAMILY = 'g2-power-law-profile'
CROWDED_SHOULDER_PROFILE_FAMILY = 'g3-crowded-shoulder-profile'
MAIN_FAMILY_NAMES = (
    MULTISCALE_DYADIC_TAIL_FAMILY,
    HEAVY_TAIL_SHOULDER_FAMILY,
    EXPONENTIAL_PROFILE_FAMILY,
    POWER_LAW_PROFILE_FAMILY,
)
FAMILY_NAMES = (
    POWER_LAW_TAIL_FAMILY,
    NEAR_THRESHOLD_DECOY_FAMILY,
    MULTISCALE_DYADIC_TAIL_FAMILY,
    HEAVY_TAIL_SHOULDER_FAMILY,
    EXPONENTIAL_PROFILE_FAMILY,
    POWER_LAW_PROFILE_FAMILY,
    CROWDED_SHOULDER_PROFILE_FAMILY,
)
NOISE_MODEL_NAMES = (
    DENSE_GAUSSIAN_NOISE,
    DENSE_STUDENT_T_NOISE,
    SPARSE_PARETO_IMPULSES_NOISE,
)
SignalLike = np.ndarray | SparseSignal
SignalSampler = Callable[[np.random.Generator], SignalLike]


def _validate_n_k(n: int, k: int) -> None:
    if n < 1 or k < 0 or k > n:
        raise ValueError('invalid n or k')


def _validate_family_inputs(n: int, k: int) -> None:
    _validate_n_k(n, k)
    if k <= 0:
        raise ValueError('family generators require k >= 1')
    if k >= n:
        raise ValueError('family generators require k < n')


def _random_signs(rng: np.random.Generator, count: int) -> np.ndarray:
    if count <= 0:
        return np.array([], dtype=float)
    return rng.choice(_SIGNS, size=count, replace=True)


def _tail_support_from_head(n: int, head_support: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = np.ones(n, dtype=bool)
    mask[np.asarray(head_support, dtype=np.int64)] = False
    support = np.flatnonzero(mask).astype(np.int64, copy=False)
    rng.shuffle(support)
    return support


def _normalize_dense_signal(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError('cannot normalize a zero vector')
    return vector / norm


def _dense_signal_from_sparse(signal: SparseSignal) -> np.ndarray:
    dense = np.zeros(signal.n, dtype=float)
    dense[np.asarray(signal.support, dtype=np.int64)] = signal.values
    return dense


def _as_sparse_signal(n: int, vector: np.ndarray, support_override: np.ndarray | None = None) -> SparseSignal:
    values = np.asarray(vector, dtype=float)
    if values.ndim != 1:
        raise ValueError('vector must be one-dimensional')
    if support_override is None:
        if values.shape != (n,):
            raise ValueError(f'expected dense length {n}, got {values.shape}')
        keep = values != 0.0
        support = np.nonzero(keep)[0]
        return SparseSignal(n=n, support=support, values=values[keep])

    support = np.asarray(support_override, dtype=object if n > _INT64_INFO.max else np.int64)
    if support.shape != values.shape:
        raise ValueError('support_override must match vector shape')
    keep = values != 0.0
    return SparseSignal(n=n, support=support[keep], values=values[keep])


def signal_l2_norm(signal: SignalLike) -> float:
    if isinstance(signal, SparseSignal):
        return signal.l2_norm()
    return float(np.linalg.norm(np.asarray(signal, dtype=float)))


def scale_signal(signal: SignalLike, scale: float) -> SignalLike:
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError('scale must be positive and finite')
    if isinstance(signal, SparseSignal):
        return SparseSignal(n=signal.n, support=signal.support, values=signal.values * scale)
    return np.asarray(signal, dtype=float) * scale


def analytical_rms_calibration_scale(perturbation_strength: float) -> float:
    if perturbation_strength < 0.0 or not math.isfinite(perturbation_strength):
        raise ValueError('perturbation_strength must be non-negative and finite')
    return 1.0 / math.sqrt(1.0 + perturbation_strength * perturbation_strength)


def make_analytically_calibrated_sampler(
    raw_sampler: SignalSampler,
    *,
    perturbation_strength: float,
) -> tuple[SignalSampler, float]:
    scale = analytical_rms_calibration_scale(perturbation_strength)

    def calibrated(rng: np.random.Generator) -> SignalLike:
        return scale_signal(raw_sampler(rng), scale)

    return calibrated, scale


def estimate_expected_norm_scaling(
    raw_sampler: SignalSampler,
    *,
    calibration_samples: int = CALIBRATION_SAMPLE_COUNT,
    calibration_seed: int = 0,
) -> float:
    if calibration_samples < 1:
        raise ValueError('calibration_samples must be positive')
    rng = np.random.default_rng(calibration_seed)
    norms = [signal_l2_norm(raw_sampler(rng)) for _ in range(calibration_samples)]
    mean_norm = float(np.mean(norms))
    if mean_norm == 0.0:
        raise ValueError('calibration sampler produced zero-norm signals')
    return 1.0 / mean_norm


def make_expected_norm_calibrated_sampler(
    raw_sampler: SignalSampler,
    *,
    calibration_samples: int = CALIBRATION_SAMPLE_COUNT,
    calibration_seed: int = 0,
) -> tuple[SignalSampler, float]:
    scale = estimate_expected_norm_scaling(
        raw_sampler,
        calibration_samples=calibration_samples,
        calibration_seed=calibration_seed,
    )

    def calibrated(rng: np.random.Generator) -> SignalLike:
        return scale_signal(raw_sampler(rng), scale)

    return calibrated, scale


def generate_dense_gaussian_perturbation(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 1:
        raise ValueError('n must be positive')
    return rng.normal(loc=0.0, scale=1.0 / math.sqrt(n), size=n)


def generate_dense_student_t_perturbation(
    n: int,
    rng: np.random.Generator,
    *,
    degrees_of_freedom: float = 3.0,
) -> np.ndarray:
    if n < 1:
        raise ValueError('n must be positive')
    if degrees_of_freedom <= 2.0:
        raise ValueError('degrees_of_freedom must exceed 2')
    variance = degrees_of_freedom / (degrees_of_freedom - 2.0)
    return rng.standard_t(df=degrees_of_freedom, size=n) / math.sqrt(variance * n)


def generate_sparse_pareto_impulse_perturbation(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    impulse_count: int | None = None,
    pareto_alpha: float = 3.0,
    x_min: float = 1.0,
) -> np.ndarray:
    _validate_n_k(n, k)
    if pareto_alpha <= 2.0:
        raise ValueError('pareto_alpha must exceed 2')
    if x_min <= 0.0:
        raise ValueError('x_min must be positive')
    count = min(n, k if impulse_count is None else impulse_count)
    if count < 0:
        raise ValueError('impulse_count must be non-negative')
    vector = np.zeros(n, dtype=float)
    if count == 0:
        return vector
    support = np.asarray(_sample_support(n, count, rng), dtype=np.int64)
    magnitudes = x_min * (1.0 + rng.pareto(pareto_alpha, size=count))
    signs = _random_signs(rng, count)
    second_moment = pareto_alpha * (x_min**2) / (pareto_alpha - 2.0)
    scale = 1.0 / math.sqrt(count * second_moment)
    vector[support] = signs * magnitudes * scale
    return vector


def generate_power_law_tail_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    tau: float,
    alpha_power: float = 1.0,
    lambda_power: float = 4.0,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if not (0.0 < tau < 1.0):
        raise ValueError('tau must lie in (0, 1)')
    if alpha_power <= 0.0 or lambda_power <= 0.0:
        raise ValueError('power-law parameters must be positive')

    vector = np.zeros(n, dtype=float)
    head_support = np.asarray(_sample_support(n, k, rng), dtype=np.int64)
    tail_support = _tail_support_from_head(n, head_support, rng)
    head_amplitude = math.sqrt((1.0 - tau * tau) / k)
    vector[head_support] = _random_signs(rng, k) * head_amplitude

    ranks = np.arange(1, tail_support.size + 1, dtype=float)
    raw_weights = np.power(lambda_power + ranks / k, -alpha_power)
    tail_values = _random_signs(rng, tail_support.size) * tau * raw_weights / float(np.linalg.norm(raw_weights))
    vector[tail_support] = tail_values
    return vector


def generate_near_threshold_decoy_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    tau: float,
    beta_decoy: float = 0.9,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if not (0.0 < tau < 1.0):
        raise ValueError('tau must lie in (0, 1)')
    if not (0.0 < beta_decoy < 1.0):
        raise ValueError('beta_decoy must lie in (0, 1)')

    vector = np.zeros(n, dtype=float)
    head_support = np.asarray(_sample_support(n, k, rng), dtype=np.int64)
    tail_support = _tail_support_from_head(n, head_support, rng)
    rng.shuffle(tail_support)
    head_amplitude = math.sqrt((1.0 - tau * tau) / k)
    decoy_amplitude = beta_decoy * head_amplitude
    decoy_count = int(math.floor((tau * tau) / (decoy_amplitude * decoy_amplitude)))
    if decoy_count + 1 > tail_support.size:
        raise ValueError('decoy family infeasible for this (n, k, tau)')

    vector[head_support] = _random_signs(rng, k) * head_amplitude
    if decoy_count:
        decoy_support = tail_support[:decoy_count]
        vector[decoy_support] = _random_signs(rng, decoy_count) * decoy_amplitude
    leftover_energy = max(0.0, tau * tau - decoy_count * decoy_amplitude * decoy_amplitude)
    if leftover_energy > 0.0:
        vector[int(tail_support[decoy_count])] = float(_random_signs(rng, 1)[0] * math.sqrt(leftover_energy))
    return vector


def generate_multiscale_dyadic_tail_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    tau: float,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if not (0.0 < tau < 1.0):
        raise ValueError('tau must lie in (0, 1)')

    vector = np.zeros(n, dtype=float)
    head_support = np.asarray(_sample_support(n, k, rng), dtype=np.int64)
    tail_support = _tail_support_from_head(n, head_support, rng)
    head_amplitude = math.sqrt((1.0 - tau * tau) / k)
    vector[head_support] = _random_signs(rng, k) * head_amplitude

    block_sizes: list[int] = []
    position = 0
    block_level = 1
    tail_size = tail_support.size
    while position < tail_size:
        block_size = min((2**block_level) * k, tail_size - position)
        block_sizes.append(block_size)
        position += block_size
        block_level += 1

    weights = np.array([2.0 ** (-(index + 1)) for index in range(len(block_sizes))], dtype=float)
    weights /= float(np.sqrt(np.sum(weights * weights)))

    position = 0
    for block_index, block_size in enumerate(block_sizes):
        block = tail_support[position:position + block_size]
        block_amplitude = tau * weights[block_index] / math.sqrt(block_size)
        vector[block] = _random_signs(rng, block_size) * block_amplitude
        position += block_size
    return vector


def generate_heavy_tail_shoulder_guard_dust_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    tau: float,
    mu_shoulder: float = 5.0,
    phi_shoulder: float = 0.85,
    alpha_shoulder: float = 3.0,
    beta_cap: float = 0.9,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if not (0.0 < tau < 1.0):
        raise ValueError('tau must lie in (0, 1)')
    if mu_shoulder <= 0.0:
        raise ValueError('mu_shoulder must be positive')
    if not (0.0 < phi_shoulder < 1.0):
        raise ValueError('phi_shoulder must lie in (0, 1)')
    if alpha_shoulder <= 0.0:
        raise ValueError('alpha_shoulder must be positive')
    if not (0.0 < beta_cap < 1.0):
        raise ValueError('beta_cap must lie in (0, 1)')

    vector = np.zeros(n, dtype=float)
    head_support = np.asarray(_sample_support(n, k, rng), dtype=np.int64)
    tail_support = _tail_support_from_head(n, head_support, rng)
    shoulder_count = int(math.ceil(mu_shoulder * k))
    if shoulder_count >= tail_support.size:
        raise ValueError('h1 family requires at least one guard-dust coordinate')

    head_amplitude = math.sqrt((1.0 - tau * tau) / k)
    vector[head_support] = _random_signs(rng, k) * head_amplitude

    shoulder_support = tail_support[:shoulder_count]
    dust_support = tail_support[shoulder_count:]
    ranks = np.arange(shoulder_count, dtype=float)
    raw_weights = np.power(1.0 + ranks / k, -alpha_shoulder)
    cap = beta_cap * head_amplitude
    target_shoulder_energy = phi_shoulder * tau * tau
    max_capped_energy = shoulder_count * cap * cap
    if max_capped_energy + 1e-15 < target_shoulder_energy:
        raise ValueError('h1 cap makes requested shoulder energy infeasible')

    def capped_energy(scale: float) -> float:
        magnitudes = np.minimum(scale * raw_weights, cap)
        return float(np.dot(magnitudes, magnitudes))

    low = 0.0
    high = math.sqrt(target_shoulder_energy / max(float(np.dot(raw_weights, raw_weights)), np.finfo(float).tiny))
    if high <= 0.0 or not math.isfinite(high):
        high = cap
    while capped_energy(high) < target_shoulder_energy:
        high *= 2.0
        if high > cap / max(float(raw_weights[-1]), np.finfo(float).tiny) * 2.0:
            break
    for _ in range(80):
        mid = 0.5 * (low + high)
        if capped_energy(mid) < target_shoulder_energy:
            low = mid
        else:
            high = mid

    shoulder_magnitudes = np.minimum(high * raw_weights, cap)
    vector[shoulder_support] = _random_signs(rng, shoulder_count) * shoulder_magnitudes

    dust_energy = (1.0 - phi_shoulder) * tau * tau
    dust_amplitude = math.sqrt(dust_energy / dust_support.size)
    vector[dust_support] = _random_signs(rng, dust_support.size) * dust_amplitude
    return vector


def generate_exponential_profile_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    lambda_exp: float,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if lambda_exp <= 0.0:
        raise ValueError('lambda_exp must be positive')
    ranks = np.arange(n, dtype=float)
    raw = np.exp(-lambda_exp * ranks / k)
    permutation = rng.permutation(n)
    vector = np.zeros(n, dtype=float)
    vector[permutation] = _random_signs(rng, n) * raw / float(np.linalg.norm(raw))
    return vector


def generate_power_law_profile_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    alpha_pl: float,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if alpha_pl <= 0.5:
        raise ValueError('alpha_pl must exceed 1/2')
    ranks = np.arange(n, dtype=float)
    raw = np.power(1.0 + ranks / k, -alpha_pl)
    permutation = rng.permutation(n)
    vector = np.zeros(n, dtype=float)
    vector[permutation] = _random_signs(rng, n) * raw / float(np.linalg.norm(raw))
    return vector


def generate_crowded_shoulder_profile_signal(
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    gamma_shoulder: float,
    lambda_roll: float = 2.0,
) -> np.ndarray:
    _validate_family_inputs(n, k)
    if gamma_shoulder < 1.0:
        raise ValueError('gamma_shoulder must be at least 1')
    if lambda_roll <= 0.0:
        raise ValueError('lambda_roll must be positive')
    ranks = np.arange(n, dtype=float)
    raw = np.exp(-lambda_roll * np.maximum(0.0, ranks / k - gamma_shoulder))
    permutation = rng.permutation(n)
    vector = np.zeros(n, dtype=float)
    vector[permutation] = _random_signs(rng, n) * raw / float(np.linalg.norm(raw))
    return vector


def generate_clean_signal(
    family_name: str,
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    family_parameter: float,
) -> np.ndarray:
    if family_name == POWER_LAW_TAIL_FAMILY:
        return generate_power_law_tail_signal(n, k, rng, tau=family_parameter)
    if family_name == NEAR_THRESHOLD_DECOY_FAMILY:
        return generate_near_threshold_decoy_signal(n, k, rng, tau=family_parameter)
    if family_name == MULTISCALE_DYADIC_TAIL_FAMILY:
        return generate_multiscale_dyadic_tail_signal(n, k, rng, tau=family_parameter)
    if family_name == HEAVY_TAIL_SHOULDER_FAMILY:
        return generate_heavy_tail_shoulder_guard_dust_signal(n, k, rng, tau=family_parameter)
    if family_name == EXPONENTIAL_PROFILE_FAMILY:
        return generate_exponential_profile_signal(n, k, rng, lambda_exp=family_parameter)
    if family_name == POWER_LAW_PROFILE_FAMILY:
        return generate_power_law_profile_signal(n, k, rng, alpha_pl=family_parameter)
    if family_name == CROWDED_SHOULDER_PROFILE_FAMILY:
        return generate_crowded_shoulder_profile_signal(n, k, rng, gamma_shoulder=family_parameter)
    raise ValueError(f'unsupported family_name {family_name!r}')


def generate_noise_signal(
    noise_model: str,
    n: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if noise_model == DENSE_GAUSSIAN_NOISE:
        return generate_dense_gaussian_perturbation(n, rng)
    if noise_model == DENSE_STUDENT_T_NOISE:
        return generate_dense_student_t_perturbation(n, rng)
    if noise_model == SPARSE_PARETO_IMPULSES_NOISE:
        return generate_sparse_pareto_impulse_perturbation(n, k, rng)
    raise ValueError(f'unsupported noise_model {noise_model!r}')


def generate_full_support_signal(
    family_name: str,
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    family_parameter: float,
    noise_model: str,
    perturbation_strength: float,
) -> np.ndarray:
    if perturbation_strength < 0.0:
        raise ValueError('perturbation_strength must be non-negative')
    clean = generate_clean_signal(family_name, n, k, rng, family_parameter=family_parameter)
    noise = generate_noise_signal(noise_model, n, k, rng)
    return clean + perturbation_strength * noise


def generate_dimensionally_hidden_signal(
    family_name: str,
    n: int,
    k: int,
    rng: np.random.Generator,
    *,
    family_parameter: float,
    noise_model: str,
    perturbation_strength: float,
    active_multiplier: int = DEFAULT_ACTIVE_SET_MULTIPLIER,
) -> SparseSignal:
    _validate_n_k(n, k)
    if active_multiplier < 1:
        raise ValueError('active_multiplier must be positive')
    active_dimension = active_multiplier * k
    if active_dimension > n:
        raise ValueError('active_dimension must not exceed n')
    local_vector = generate_full_support_signal(
        family_name,
        active_dimension,
        k,
        rng,
        family_parameter=family_parameter,
        noise_model=noise_model,
        perturbation_strength=perturbation_strength,
    )
    active_universe = _sample_support(n, active_dimension, rng)
    return _as_sparse_signal(n, local_vector, support_override=np.asarray(active_universe, dtype=object if n > _INT64_INFO.max else np.int64))
