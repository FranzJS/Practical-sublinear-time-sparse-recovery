# Python Code

This directory contains the Python reference implementation, signal generators,
tests, and benchmark orchestration scripts for the paper artifact.

## Package

- `fastcs/coding.py`: structured-balanced and random-balanced identifier coding.
- `fastcs/count_sketch.py`: seed-based Count-Sketch measurement and query logic.
- `fastcs/tail_estimation.py`: tail-norm estimation routines.
- `fastcs/fischer2025.py`: weighted-hypergraph peeling sparse-recovery implementation.
- `fastcs/manuscript_signals.py`: signal families used in the manuscript benchmark.
- `fastcs/gaussian_cosamp.py`: Gaussian-measurement CoSaMP reference implementation.
- `fastcs/study.py`: grid, accounting, and recovery-metric helpers.

## Benchmark Entry Points

- `run_revised_manuscript_benchmark.py`: umbrella runner for the benchmark used by the paper.
- `run_fischer2025_full_manuscript_benchmark.py`: WHPSR full-support and embedded benchmark runner.
- `run_gaussian_cosamp_baseline_benchmark.py`: Gaussian CoSaMP baseline and runtime-scaling runner.
- `run_fischer2025_manuscript_minimal_benchmark.py`: small Python-only smoke benchmark.

The full manuscript benchmark uses the native C++ executables in `code/cpp` for
the main large-scale runs. The Python implementation remains useful for reading,
testing, and smaller reference experiments.

## Environment

```bash
conda env create -f code/python/environment.yaml
conda activate fast-cs-wiki
```

or install the same dependencies in another Python 3.12 environment:
`numpy`, `scipy`, `matplotlib`, `pytest`, and `hypothesis`.

## Tests

From the artifact root:

```bash
PYTHONPATH=code/python python -m pytest code/python/tests
```
