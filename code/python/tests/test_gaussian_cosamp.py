from __future__ import annotations

import numpy as np

from fastcs.gaussian_cosamp import cosamp, gaussian_measure


def test_gaussian_cosamp_respects_output_sparsity() -> None:
    rng = np.random.default_rng(123)
    n = 64
    m = 48
    signal = np.zeros(n)
    support = np.array([3, 11, 47])
    signal[support] = np.array([1.0, -0.8, 0.5])
    matrix, measurements = gaussian_measure(signal, m=m, rng=rng)
    result = cosamp(matrix, measurements, output_sparsity=6, max_iters=4)
    assert result.support.size <= 6
    assert np.isfinite(result.final_residual_norm)
    assert set(support).intersection(set(result.support.tolist()))
