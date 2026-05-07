from __future__ import annotations

import numpy as np

from fastcs.count_sketch import CountSketchPlan
from fastcs.fischer2025 import Fischer2025Parameters, Fischer2025Plan
from fastcs.signals import SparseSignal, generate_exact_sparse_signal_model
from run_fischer2025_compact_signal_experiment import build_argument_parser


def test_compact_experiment_parser_accepts_power_expressions() -> None:
    parser = build_argument_parser()
    args = parser.parse_args(['--n', '2**100', '--k', '1'])
    assert args.n == 2**100
    assert args.k == 1


def test_exact_sparse_signal_model_supports_large_n() -> None:
    n = 2**100
    signal = generate_exact_sparse_signal_model(
        n,
        3,
        np.random.default_rng(1),
        amplitude_low=1.0,
        amplitude_high=1.0,
    )
    assert signal.n == n
    assert signal.nnz == 3
    assert signal.support.dtype == object
    assert len(set(signal.support.tolist())) == 3
    assert all(0 <= int(index) < n for index in signal.support.tolist())


def test_count_sketch_supports_large_sparse_indices() -> None:
    n = 2**100
    plan = CountSketchPlan.random(n=n, width=31, depth=7, rng=np.random.default_rng(2))
    support = np.array([2**99 + 17], dtype=object)
    values = np.array([1.5], dtype=float)
    measurement = plan.measure_sparse(support, values)
    assert plan.query(measurement, support[0]) == 1.5


def test_fischer_structured_balanced_recovers_large_n_one_sparse_signal() -> None:
    n = 2**100
    params = Fischer2025Parameters(
        n=n,
        k=1,
        epsilon=1.0,
        coding_scheme='structured-balanced',
        alpha_bucket=24,
        alpha_signature=1,
        structured_redundancy_factor=1.1,
        structured_min_symbol_errors=1,
        structured_min_inner_distance=2,
        alpha_count_sketch=12,
        count_sketch_depth=7,
        theta_accept=0.05,
        beta_output=1.0,
        alpha_sample=16.0,
        c0=32,
        tail_repetitions=11,
        decode_max_distance_fraction=0.3,
        compute_code_distance_diagnostics=False,
    )
    plan = Fischer2025Plan.random(params, seed=2)
    signal = SparseSignal(
        n=n,
        support=np.array([2**99 + 17], dtype=object),
        values=np.array([1.0], dtype=float),
    )
    result = plan.measure_and_recover_signal(signal)
    assert signal.allclose(result.support, result.values)
    assert result.support.tolist() == signal.support.tolist()
    assert result.diagnostics.coding_scheme == 'structured-balanced'

