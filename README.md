# Practical Sublinear-Time Sparse Recovery Artifact

This repository contains the public-facing code and data artifact for
`Practical Sublinear-Time Sparse Recovery`.

Public repository:
https://github.com/FranzJS/Practical-sublinear-time-sparse-recovery

The artifact is intentionally narrower than the private research wiki. It
contains the implementation, signal families, benchmark runners, curated
benchmark output tables, and scripts needed to regenerate the recovery-summary
figures from the paper. It omits Obsidian notes, manuscript drafts, transient
build products, benchmark chunk logs, and other private working files.

## Contents

- `code/python/fastcs/`: readable Python implementation of the WHPSR algorithm,
  signal families, Count-Sketch routines, tail estimation, and study helpers.
- `code/python/run_*.py`: Python benchmark orchestration and smoke-test runners.
- `code/cpp/`: C++ implementation used for the large manuscript benchmark runs.
- `data/revised-manuscript-benchmark/`: curated benchmark output tables used by
  the paper.
- `scripts/plot_recovery_summaries.py`: regenerates the full-support and
  embedded recovery-summary figures from the included trial-level data.
- `figures/`: generated copies of the two recovery-summary figures.

## Included Data

The complete private benchmark run directory is larger because it includes
chunk-level logs and transient execution state. This artifact includes the
consolidated data tables that are needed for paper-level reproduction:

- WHPSR manuscript benchmark: `198000` trial rows and `1980` condition rows.
- Gaussian CoSaMP full-support baseline: `19200` trial rows.
- Gaussian CoSaMP runtime-scaling benchmark: `180` trial rows.

The large trial tables are stored as `trials.csv.gz`. The plotting scripts read
the compressed files directly.

Checksums for the included data files are recorded in `CHECKSUMS.sha256`.

## License

Code is licensed under the MIT License; see `LICENSE`.

Benchmark data under `data/` and generated figures under `figures/` are licensed
under CC BY 4.0; see `LICENSE-DATA.md`.

## Environment

Use the included conda environment file:

```bash
conda env create -f code/python/environment.yaml
conda activate fast-cs-wiki
```

or install equivalent Python 3.12 packages:

```bash
python -m pip install numpy scipy matplotlib pytest hypothesis
```

For Codex Cloud or other fresh automation environments, you can also run the
checked-in setup helper:

```bash
scripts/setup_codex_cloud.sh
```

The helper installs the Python dependencies, builds the C++ binaries, and runs a
quick C++ smoke test without launching the full manuscript benchmark.

## Regenerate Figures

From the repository root:

```bash
PYTHONPATH=code/python python scripts/make_figures.py
```

This writes:

- `figures/full-support-recovery-summary.pdf`
- `figures/embedded-recovery-summary.pdf`

To regenerate one figure:

```bash
PYTHONPATH=code/python python scripts/plot_recovery_summaries.py --summary full-support
PYTHONPATH=code/python python scripts/plot_recovery_summaries.py --summary embedded
```

## Run Tests

```bash
PYTHONPATH=code/python python -m pytest code/python/tests
```

## Build C++

```bash
cmake -S code/cpp -B code/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/cpp/build -j
code/cpp/build/fastcs_cpp_tests
```

## Rerun Benchmarks

The full manuscript benchmark is computationally larger than the tests. The
umbrella runner used for the paper is:

```bash
PYTHONPATH=code/python python code/python/run_revised_manuscript_benchmark.py \
  --output-dir results/revised-manuscript-benchmark
```

A small end-to-end smoke run is available:

```bash
PYTHONPATH=code/python python code/python/run_revised_manuscript_benchmark.py \
  --smoke \
  --output-dir results/smoke
```

## Release Status

Before making this public, add the final paper metadata and fill in citation
information. See `RELEASE_CHECKLIST.md`.
