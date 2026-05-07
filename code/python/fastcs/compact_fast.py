from __future__ import annotations

from .fischer2025 import Fischer2025Parameters, Fischer2025Plan
from .signals import SparseSignal

REFERENCE_EXECUTION_TIER = 'reference'
COMPACT_FAST_EXECUTION_TIER = 'compact-fast'


def validate_execution_tier(execution_tier: str) -> None:
    if execution_tier not in {REFERENCE_EXECUTION_TIER, COMPACT_FAST_EXECUTION_TIER}:
        raise ValueError(
            f'unsupported execution tier {execution_tier!r}; '
            f'expected {REFERENCE_EXECUTION_TIER!r} or {COMPACT_FAST_EXECUTION_TIER!r}'
        )


def compact_fast_runtime_contract() -> str:
    return (
        'structured-balanced coding only; sparse signal models only; '
        'seed-only Count-Sketch and tail-estimator state; '
        'code-distance diagnostics disabled; '
        'runtime scales with compact signal size and polylogarithmically in n'
    )


def validate_compact_fast_params(params: Fischer2025Parameters) -> None:
    violations: list[str] = []
    if params.coding_scheme != 'structured-balanced':
        violations.append("compact-fast tier requires coding_scheme='structured-balanced'")
    if params.compute_code_distance_diagnostics:
        violations.append('compact-fast tier requires compute_code_distance_diagnostics=False')
    if violations:
        raise ValueError('; '.join(violations))


def validate_compact_fast_signal(signal: object, params: Fischer2025Parameters) -> SparseSignal:
    if not isinstance(signal, SparseSignal):
        raise ValueError('compact-fast tier requires SparseSignal inputs and rejects dense length-n vectors')
    if signal.n != params.n:
        raise ValueError(f'compact-fast signal length {signal.n} does not match n={params.n}')
    return signal


def validate_compact_fast_plan(plan: Fischer2025Plan) -> None:
    violations: list[str] = []
    if plan.count_sketch.is_materialized:
        violations.append('compact-fast tier requires seed-only Count-Sketch state')
    if plan.tail_estimator.is_materialized:
        violations.append('compact-fast tier requires seed-only tail-estimator state')
    if getattr(plan.codebook, 'codewords', None) is not None:
        violations.append('compact-fast tier requires on-demand codewords')
    if violations:
        raise ValueError('; '.join(violations))
