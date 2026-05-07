from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from fastcs.manuscript_signals import (
    CALIBRATION_SAMPLE_COUNT,
    DEFAULT_ACTIVE_SET_MULTIPLIER,
    CROWDED_SHOULDER_PROFILE_FAMILY,
    DENSE_GAUSSIAN_NOISE,
    DENSE_STUDENT_T_NOISE,
    EXPONENTIAL_PROFILE_FAMILY,
    HEAVY_TAIL_SHOULDER_FAMILY,
    MULTISCALE_DYADIC_TAIL_FAMILY,
    NEAR_THRESHOLD_DECOY_FAMILY,
    POWER_LAW_PROFILE_FAMILY,
    POWER_LAW_TAIL_FAMILY,
    SPARSE_PARETO_IMPULSES_NOISE,
    analytical_rms_calibration_scale,
    estimate_expected_norm_scaling,
    generate_clean_signal,
    generate_dimensionally_hidden_signal,
    generate_full_support_signal,
    generate_heavy_tail_shoulder_guard_dust_signal,
    generate_noise_signal,
    make_analytically_calibrated_sampler,
    make_expected_norm_calibrated_sampler,
    signal_l2_norm,
)
from fastcs.signals import SparseSignal


def test_clean_signal_families_are_unit_norm() -> None:
    cases = [
        (POWER_LAW_TAIL_FAMILY, 0.2),
        (NEAR_THRESHOLD_DECOY_FAMILY, 0.4),
        (MULTISCALE_DYADIC_TAIL_FAMILY, 0.4),
        (HEAVY_TAIL_SHOULDER_FAMILY, 0.4),
        (EXPONENTIAL_PROFILE_FAMILY, 1.0),
        (POWER_LAW_PROFILE_FAMILY, 1.5),
        (CROWDED_SHOULDER_PROFILE_FAMILY, 3.0),
    ]
    for family_name, family_parameter in cases:
        vector = generate_clean_signal(family_name, 512, 16, np.random.default_rng(7), family_parameter=family_parameter)
        assert vector.shape == (512,)
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_h1_has_capped_shoulder_and_guard_dust() -> None:
    n = 512
    k = 16
    tau = 0.4
    vector = generate_heavy_tail_shoulder_guard_dust_signal(n, k, np.random.default_rng(7), tau=tau)
    magnitudes = np.sort(np.abs(vector))[::-1]
    assert np.isclose(np.linalg.norm(vector), 1.0)
    assert np.isclose(np.linalg.norm(magnitudes[k:]), tau)
    assert magnitudes[k] < magnitudes[k - 1]
    assert np.count_nonzero(vector) == n


def test_noise_models_have_expected_second_moment_scale() -> None:
    n = 256
    k = 16
    trials = 256
    for noise_model in (DENSE_GAUSSIAN_NOISE, DENSE_STUDENT_T_NOISE, SPARSE_PARETO_IMPULSES_NOISE):
        rng = np.random.default_rng(19)
        energies = [float(np.dot(noise, noise)) for noise in (generate_noise_signal(noise_model, n, k, rng) for _ in range(trials))]
        assert np.isclose(float(np.mean(energies)), 1.0, rtol=0.2)


def test_hidden_signal_is_sparse_and_large_n_safe() -> None:
    n = 2**60
    k = 8
    signal = generate_dimensionally_hidden_signal(
        POWER_LAW_TAIL_FAMILY,
        n,
        k,
        np.random.default_rng(11),
        family_parameter=0.2,
        noise_model=DENSE_GAUSSIAN_NOISE,
        perturbation_strength=0.1,
    )
    assert isinstance(signal, SparseSignal)
    assert signal.n == n
    assert signal.nnz <= DEFAULT_ACTIVE_SET_MULTIPLIER * k
    assert all(0 <= int(index) < n for index in signal.support.tolist())


def test_analytical_rms_calibration_scale_matches_manuscript_formula() -> None:
    assert np.isclose(analytical_rms_calibration_scale(0.0), 1.0)
    assert np.isclose(analytical_rms_calibration_scale(0.1), 1.0 / np.sqrt(1.0 + 0.1**2))
    assert np.isclose(analytical_rms_calibration_scale(0.3), 1.0 / np.sqrt(1.0 + 0.3**2))


def test_analytically_calibrated_sampler_uses_rms_scale() -> None:
    def raw_sampler(rng: np.random.Generator):
        return generate_full_support_signal(
            POWER_LAW_TAIL_FAMILY,
            512,
            16,
            rng,
            family_parameter=0.2,
            noise_model=DENSE_GAUSSIAN_NOISE,
            perturbation_strength=0.1,
        )

    calibrated_sampler, scale = make_analytically_calibrated_sampler(raw_sampler, perturbation_strength=0.1)
    assert np.isclose(scale, 1.0 / np.sqrt(1.0 + 0.1**2))
    rng = np.random.default_rng(321)
    norms = [signal_l2_norm(calibrated_sampler(rng)) for _ in range(128)]
    assert np.isclose(float(np.sqrt(np.mean(np.square(norms)))), 1.0, atol=0.03)


def test_expected_norm_calibration_estimates_finite_scale() -> None:
    def raw_sampler(rng: np.random.Generator):
        return generate_full_support_signal(
            EXPONENTIAL_PROFILE_FAMILY,
            512,
            16,
            rng,
            family_parameter=1.0,
            noise_model=DENSE_STUDENT_T_NOISE,
            perturbation_strength=0.1,
        )

    scale = estimate_expected_norm_scaling(raw_sampler, calibration_samples=CALIBRATION_SAMPLE_COUNT, calibration_seed=123)
    assert np.isfinite(scale)
    assert scale > 0.0

    calibrated_sampler, calibrated_scale = make_expected_norm_calibrated_sampler(
        raw_sampler,
        calibration_samples=CALIBRATION_SAMPLE_COUNT,
        calibration_seed=123,
    )
    assert np.isclose(scale, calibrated_scale)
    rng = np.random.default_rng(321)
    norms = [signal_l2_norm(calibrated_sampler(rng)) for _ in range(64)]
    assert np.isclose(float(np.mean(norms)), 1.0, atol=0.1)


def test_minimal_benchmark_script_smoke() -> None:
    script = Path(__file__).resolve().parents[1] / 'run_fischer2025_manuscript_minimal_benchmark.py'
    output = Path(__file__).resolve().parents[3] / 'results/fischer2025-manuscript-minimal-benchmark.csv'
    if output.exists():
        output.unlink()
    completed = subprocess.run(
        [sys.executable, str(script)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '[setup]' in completed.stdout
    assert 'calibration_mode: analytical-rms' in completed.stdout
    assert '[recovery]' in completed.stdout
    assert '[timing]' in completed.stdout
    assert 'benchmark_name: fischer2025-manuscript-minimal-benchmark' in completed.stdout
    assert 'overall_success_rate_r_le_2:' in completed.stdout
    assert 'count_sketch_depth_multiplier: 1.000000' in completed.stdout
    assert 'full_c_constant:' in completed.stdout
    assert 'hidden_c_constant:' in completed.stdout
    assert 'c_constant:' in completed.stdout
    assert 'condition full-c1-gaussian::c1-power-law-tail::dense-gaussian' in completed.stdout
    assert 'condition hidden-g3-pareto::g3-crowded-shoulder-profile::sparse-pareto-impulses' in completed.stdout
    assert output.exists()
    with output.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {row['benchmark_tier'] for row in rows} == {'full-support', 'dimensionally-hidden'}
    assert {row['calibration_mode'] for row in rows} == {'analytical-rms'}
    assert {row['noise_model'] for row in rows} == {
        DENSE_GAUSSIAN_NOISE,
        DENSE_STUDENT_T_NOISE,
        SPARSE_PARETO_IMPULSES_NOISE,
    }
