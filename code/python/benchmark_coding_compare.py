from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from fastcs.coding import BalancedCodebook, StructuredBalancedCodebook, structured_signature_length
from fastcs.fischer2025 import Fischer2025Parameters, Fischer2025Plan
from fastcs.signals import generate_sparse_plus_gaussian_tail_signal


def benchmark(args: argparse.Namespace) -> dict[str, float | int]:
    n = args.n
    rng = np.random.default_rng(args.seed)

    matched_length = structured_signature_length(n)
    random_codebook = BalancedCodebook.random(
        size=n,
        length=matched_length,
        rng=np.random.default_rng(args.seed + 1),
        compute_min_distance=False,
    )
    structured_codebook = StructuredBalancedCodebook.build(
        size=n,
        compute_min_distance=False,
    )

    sample_indices = rng.integers(0, n, size=args.decode_samples, endpoint=False)
    words: list[np.ndarray] = []
    flips_per_block = max(1, (structured_codebook.design.inner_min_distance - 1) // 2)
    block_len = structured_codebook.design.block_length
    for idx in sample_indices:
        word = structured_codebook.codeword(int(idx))
        corrupted = word.copy()
        block = int(rng.integers(0, structured_codebook.design.outer_symbols))
        start = block * block_len
        stop = start + block_len
        flip_positions = rng.choice(np.arange(start, stop), size=flips_per_block, replace=False)
        corrupted[flip_positions] = ~corrupted[flip_positions]
        words.append(corrupted)

    for word in words[: min(10, len(words))]:
        random_codebook.decode(word)
        structured_codebook.decode(word)

    random_decode_times: list[float] = []
    structured_decode_times: list[float] = []
    for word in words:
        t0 = time.perf_counter()
        random_codebook.decode(word)
        random_decode_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        structured_codebook.decode(word)
        structured_decode_times.append(time.perf_counter() - t0)

    common_kwargs = dict(
        n=n,
        k=args.k,
        epsilon=args.epsilon,
        alpha_bucket=args.alpha_bucket,
        alpha_signature=args.alpha_signature,
        alpha_count_sketch=args.alpha_count_sketch,
        count_sketch_depth=args.count_sketch_depth,
        theta_accept=args.theta_accept,
        beta_output=args.beta_output,
        alpha_sample=args.alpha_sample,
        c0=args.c0,
        tail_repetitions=args.tail_repetitions,
        decode_max_distance_fraction=args.decode_max_distance_fraction,
        compute_code_distance_diagnostics=False,
    )

    params_random = Fischer2025Parameters(coding_scheme='random-balanced', **common_kwargs)
    params_structured = Fischer2025Parameters(coding_scheme='structured-balanced', **common_kwargs)

    signal = generate_sparse_plus_gaussian_tail_signal(
        n,
        args.k,
        np.random.default_rng(args.seed + 2),
        head_amplitude=args.head_amplitude,
        tail_std=args.tail_std,
    )

    plan_random = Fischer2025Plan.random(params_random, seed=args.seed + 100)
    plan_structured = Fischer2025Plan.random(params_structured, seed=args.seed + 100)
    measurement_random = plan_random.measure(signal)
    measurement_structured = plan_structured.measure(signal)

    plan_random.recover(measurement_random)
    plan_structured.recover(measurement_structured)

    random_recover_times: list[float] = []
    structured_recover_times: list[float] = []
    last_random = None
    last_structured = None
    for _ in range(args.recover_repetitions):
        t0 = time.perf_counter()
        last_random = plan_random.recover(measurement_random)
        random_recover_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        last_structured = plan_structured.recover(measurement_structured)
        structured_recover_times.append(time.perf_counter() - t0)

    assert last_random is not None and last_structured is not None

    return {
        'n': n,
        'matched_signature_length': matched_length,
        'native_random_signature_length': params_random.signature_length,
        'native_structured_signature_length': params_structured.signature_length,
        'coding_random_decode_mean_ms': 1000.0 * statistics.mean(random_decode_times),
        'coding_random_decode_median_ms': 1000.0 * statistics.median(random_decode_times),
        'coding_structured_decode_mean_ms': 1000.0 * statistics.mean(structured_decode_times),
        'coding_structured_decode_median_ms': 1000.0 * statistics.median(structured_decode_times),
        'coding_speedup_mean': statistics.mean(random_decode_times) / statistics.mean(structured_decode_times),
        'coding_speedup_median': statistics.median(random_decode_times) / statistics.median(structured_decode_times),
        'recover_random_mean_ms': 1000.0 * statistics.mean(random_recover_times),
        'recover_random_median_ms': 1000.0 * statistics.median(random_recover_times),
        'recover_structured_mean_ms': 1000.0 * statistics.mean(structured_recover_times),
        'recover_structured_median_ms': 1000.0 * statistics.median(structured_recover_times),
        'recover_speedup_mean': statistics.mean(random_recover_times) / statistics.mean(structured_recover_times),
        'recover_speedup_median': statistics.median(random_recover_times) / statistics.median(structured_recover_times),
        'random_bucket_pops': last_random.diagnostics.bucket_pops,
        'structured_bucket_pops': last_structured.diagnostics.bucket_pops,
        'random_queries': last_random.diagnostics.count_sketch_queries,
        'structured_queries': last_structured.diagnostics.count_sketch_queries,
        'random_support_size': int(last_random.support.size),
        'structured_support_size': int(last_structured.support.size),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Quick benchmark of Fischer2025 coding schemes.')
    parser.add_argument('--n', type=int, default=10_000)
    parser.add_argument('--k', type=int, default=32)
    parser.add_argument('--epsilon', type=float, default=0.2)
    parser.add_argument('--alpha-bucket', type=float, default=16.0)
    parser.add_argument('--alpha-signature', type=float, default=32.0)
    parser.add_argument('--alpha-count-sketch', type=float, default=8.0)
    parser.add_argument('--count-sketch-depth', type=int, default=7)
    parser.add_argument('--theta-accept', type=float, default=0.5)
    parser.add_argument('--beta-output', type=float, default=3.0)
    parser.add_argument('--alpha-sample', type=float, default=64.0)
    parser.add_argument('--c0', type=int, default=128)
    parser.add_argument('--tail-repetitions', type=int, default=9)
    parser.add_argument('--decode-max-distance-fraction', type=float, default=0.25)
    parser.add_argument('--head-amplitude', type=float, default=6.0)
    parser.add_argument('--tail-std', type=float, default=0.03)
    parser.add_argument('--decode-samples', type=int, default=200)
    parser.add_argument('--recover-repetitions', type=int, default=5)
    parser.add_argument('--seed', type=int, default=12345)
    args = parser.parse_args()
    print(json.dumps(benchmark(args), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
