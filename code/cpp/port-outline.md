---
type: memo
domain: classical
status: working
origin: agent-synthesis
verification: partial
tags: []
---

# C++ Port Outline

## Goal

Port the computational experiment stack for the Fischer2025 prototype from Python into C++, while keeping the current Python implementation as the correctness reference.

The target scope is the performance-relevant experiment code only. This does **not** include repo tooling such as query-log helpers, lint helpers, source-note scaffolds, or wiki-maintenance scripts.

## Port boundary

The intended C++ port covers the effective contents of the current `fastcs` experiment stack:

- `code/python/fastcs/hash_utils.py`
- `code/python/fastcs/coding.py`
- `code/python/fastcs/count_sketch.py`
- `code/python/fastcs/tail_estimation.py`
- `code/python/fastcs/fischer2025.py`
- `code/python/fastcs/signals.py`
- `code/python/fastcs/manuscript_signals.py`
- the benchmark/study helpers needed to execute experiments and compare outputs

The Python benchmark drivers may remain as front ends initially, with the heavy kernels moved behind a `pybind11` extension.

## Non-goals

The following should remain in Python unless a later reason appears:

- `code/python/scaffold_query_log.py`
- `code/python/repo_lint.py`
- note-search and wiki-maintenance scripts
- manuscript or wiki operations

## High-level architecture

The recommended architecture is a layered one.

1. **Core C++ library**
   - Pure C++ implementation of data structures, signal generators, hashing, sketching, and recovery.
   - No Python-specific logic in the core.

2. **Python binding layer**
   - Thin `pybind11` wrapper exposing selected classes and functions.
   - Python remains the orchestration layer during the transition.

3. **Benchmark integration layer**
   - Existing Python drivers gain a switch or alternate code path for using C++ kernels.
   - During migration, Python and C++ implementations should be runnable side by side.

4. **Optional future native drivers**
   - After parity and performance are established, selected benchmark drivers can be reimplemented as native C++ executables if that removes remaining orchestration overhead.

## Guiding principles

- Preserve the current algorithmic semantics first; optimize second.
- Keep parameter names and meanings aligned with the Python reference.
- Treat the Python implementation as the oracle for regression testing.
- Do not require bit-for-bit RNG matching.
- Do require distributional agreement and agreement in expectation for repeated runs of the same benchmark setting.
- Avoid premature template complexity. Start with concrete `double`, `uint64_t`, and compact index types.
- Keep the dense reference tier and compact sparse tier both supported.

## Main correctness standard

Exact seed-matched outputs are not required.

Instead, correctness should be checked at four levels.

1. **Deterministic structural parity**
   - parameter validation behavior
   - measurement-count formulas
   - output-cap formulas
   - signature-length schedules
   - Count-Sketch depth schedules
   - support-size and normalization invariants

2. **Single-run numerical parity where feasible**
   - for deterministic helper functions not involving RNG, outputs should match exactly or to numerical tolerance
   - for RNG-driven routines, use fixed synthetic fixtures when possible

3. **Distributional parity**
   - for each signal family and noise model, repeated draws should match the Python reference on summary statistics such as mean norm, tail norm, top-k energy fraction, support-size distributions, and outlier frequencies

4. **Benchmark-level parity in expectation**
   - for the same benchmark setting and enough repeated runs, the Python and C++ implementations should converge to the same aggregate metrics within statistical tolerance
   - this is the real acceptance criterion for the final port

## Statistical parity plan

This project needs an explicit expectation-level validation plan.

For each selected benchmark setting, run both implementations for a reasonably large number of independent trials and compare:

- mean and median `R(x, x_hat)`
- success rate `R <= 2`
- mean support recall
- mean support precision
- mean support F1
- mean candidate count
- mean recovered support size
- mean runtime per trial

For the signal generators, also compare:

- empirical mean `||x||_2`
- empirical mean `||x_{-k}||_2`
- empirical quantiles of `||x_{-k}||_2`
- head/tail energy decomposition
- fraction of trials where perturbation creates new top-k coordinates

Acceptance should be based on confidence intervals or a predefined tolerance band, not on exact run-by-run matching.

A practical first rule is:

- require the C++ aggregate metric to land within either
  - a 95% confidence interval estimated from the Python repeated-run baseline, or
  - a small fixed relative tolerance when the variance is tiny.

## Recommended implementation stages

### Stage 0: Build skeleton and conventions

Deliverables:

- `code/cpp/` directory structure
- `CMakeLists.txt`
- `pybind11` extension target
- consistent namespace, file naming, and build output conventions
- minimal smoke-test module importable from Python

Decisions to make:

- namespace, for example `fastcs_cpp`
- source layout, for example `include/`, `src/`, `bindings/`, `tests/`
- whether benchmark executables should be built from the start or only the Python extension

### Stage 1: Shared data structures and utilities

Implement first:

- sparse signal representation
- dense vector helpers
- index validation helpers
- top-k support helper
- best-k tail norm helper
- serialization or conversion helpers for Python interop

Key design questions:

- support storage type for very large `n`
- sorted vs unsorted support invariants
- ownership model for dense arrays passed through `pybind11`

This stage should also define the canonical in-memory forms for:

- `SparseSignal`
- recovery outputs
- diagnostics structs
- measurement objects

### Stage 2: Hashing and random utility kernels

Implement:

- `splitmix64`
- bucket hashing
n- sign hashing
- uniform and normal hash-derived helpers if still needed
- sampling support helpers used by signal generators

This stage is critical because profiling shows hashing is one of the dominant hot paths.

Requirements:

- deterministic behavior within the C++ implementation
- clear 64-bit overflow semantics
- efficient scalar and batched APIs

Validation:

- unit tests against known fixtures
- collision and balance sanity checks
- microbenchmarks relative to Python

### Stage 3: Codebook and coding layer

Implement:

- balanced codeword helpers
- structured code design
- structured codebook generation
- decode logic
- code-distance diagnostics where needed

This is a priority because profiling showed structured code design as a major cost center.

Optimization opportunities to plan for early:

- cache structured code designs keyed by parameter tuple
- cache inner balanced block sequences
- avoid rebuilding code design for every plan when only `n` and code parameters are unchanged
- materialize codewords only when explicitly requested

Validation:

- parity on signature length and design metadata
- decode correctness under controlled perturbations
- code-distance sanity checks on small instances

### Stage 4: Count-Sketch and tail estimator

Implement:

- Count-Sketch plan
- seed-only and materialized modes if both are still needed
- measurement accumulation for dense and sparse signals
- query logic
- tail-estimator plan and measurement logic

Requirements:

- preserve the scale-invariant parameter interpretation already adopted in Python
- preserve the compact-fast execution-tier constraints where intended
- support both dense full-support signals and sparse compact signals efficiently

Validation:

- synthetic sparse fixtures with known answers
- repeated-run agreement on estimator distributions
- timing breakdown checks against Python

### Stage 5: End-to-end Fischer2025 measurement and recovery

Implement:

- parameter object
- plan construction
- measurement combination
- recovery loop
- diagnostics
- compact-fast validation rules

This stage should initially match the Python control flow closely enough to make debugging manageable.

Then optimize:

- eliminate unnecessary temporary allocations
- fuse repeated hash/sign operations where possible
- precompute repeated bucket/codeword structures per plan
- parallelize outer loops only after correctness is stable

Validation:

- end-to-end parity on small deterministic fixtures
- repeated-run metric convergence against Python on selected benchmark settings
- exact preservation of formula-based metadata such as measurement counts and `C = m / (k log_2 n)`

### Stage 6: Signal families and manuscript benchmark families

Implement:

- existing compact and classical test families from `signals.py`
- all six manuscript signal families
- all three manuscript noise models
- dimensionally hidden embedding model
- expected-norm calibration helpers

Since the plan is to keep the dense full-support benchmark at large `n`, these generators do belong in the C++ port.

Requirements:

- preserve normalization conventions exactly up to floating-point tolerance
- preserve active-universe semantics for the dimensionally hidden tier
- avoid dense materialization when the family has an intrinsically sparse form

Validation:

- family-by-family summary-statistic comparison against Python
- expected-norm calibration comparison
- tail-energy distribution comparison

### Stage 7: Study and benchmark helpers

Implement the minimum benchmark-facing helpers needed to run the existing experiments:

- measurement accounting
- recovery evaluation metrics
- parameter-grid execution helpers
- CSV-friendly result structs or Python dictionaries

At this stage, Python can still orchestrate sweeps while calling into C++ for the heavy computation.

### Stage 8: Benchmark switching and regression suite

Add side-by-side benchmark execution paths:

- Python reference path
- C++ accelerated path

Create regression suites for:

- per-module unit tests
- statistical parity tests
- benchmark smoke tests
- large-`n` compact-fast smoke tests

This stage is where the project becomes operationally useful.

## Proposed directory layout

A reasonable initial layout is:

```text
code/cpp/
  CMakeLists.txt
  README.md
  include/
    fastcs_cpp/
      sparse_signal.hpp
      hash_utils.hpp
      coding.hpp
      count_sketch.hpp
      tail_estimation.hpp
      fischer2025.hpp
      signals.hpp
      manuscript_signals.hpp
      study.hpp
  src/
    hash_utils.cpp
    coding.cpp
    count_sketch.cpp
    tail_estimation.cpp
    fischer2025.cpp
    signals.cpp
    manuscript_signals.cpp
    study.cpp
  bindings/
    pybind_module.cpp
  tests/
    ...
```

This is only a starting point; exact filenames can change.

## RNG strategy

We do not require matching NumPy’s bitstreams.

But we do need stable and auditable random-generation semantics.
The C++ side therefore needs:

- one explicit RNG abstraction,
- seeded reproducibility within C++,
- clear rules for spawning independent streams,
- no accidental use of global RNG state.

A likely approach is:

- `std::mt19937_64` or another explicit 64-bit engine for high-level sampling,
- locally implemented support-sampling routines,
- explicit mapping from benchmark seed inputs to engine initialization.

The exact engine should be chosen once and then fixed across the port.

## Performance priorities

Based on the Python profiles already run, the likely first-order performance priorities are:

1. structured code design and repeated codebook construction
2. hash functions and sign/bucket computations
3. measurement loops for dense full-support signals
4. Count-Sketch query loops
5. decode-side tight loops
6. signal generation for large dense families

So even though the whole computational stack should be ported, the optimization focus should follow that order.

## Caching plan

The C++ implementation should support explicit caching for objects that are reused across many trials of the same fixed setting.

High-value cache candidates:

- structured code design metadata
- balanced inner-code sequences
- codebooks keyed by `(n, coding parameters)`
- plan components keyed by parameter tuple and plan seed when appropriate
- possibly calibration artifacts for fixed settings if the benchmark design allows it

This needs careful interface design so caches are reusable across sweeps without introducing hidden state bugs.

## Parallelism plan

Parallelism should come after baseline correctness.

Natural later parallelism points:

- independent trials within a benchmark setting
- independent calibration samples
- independent parameter-grid points
- some dense measurement loops if memory bandwidth allows benefit

The likely first implementation should remain single-threaded but thread-safe enough that outer parallelism can be added cleanly.

## Testing plan

### Unit tests

Per-module tests for:

- hashing
- support sampling
- sparse signal invariants
- code design
- Count-Sketch primitives
- tail-estimator primitives
- metric helpers

### Cross-language parity tests

Python tests that:

- call the Python reference implementation
- call the C++ implementation through bindings
- compare outputs or repeated-run aggregates

### Statistical parity tests

A dedicated suite should compare repeated-run behavior for selected benchmark settings.

At minimum cover:

- one easy and one hard full-support setting
- one easy and one hard dimensionally hidden setting
- one heavy-tailed perturbation setting
- one crowded-shoulder setting

### Performance regression tests

Not strict pass/fail at first, but record:

- time per trial
- time split between plan construction, measurement, and recovery
- memory footprint for representative settings

## Suggested first benchmark parity panel

Before broad rollout, define a small fixed panel such as:

- full-support: `C1 + dense Gaussian`, `(n,k) = (2^16, 2^6)`
- full-support: `G2 + dense Student-t`, `(n,k) = (2^18, 2^8)`
- hidden: `C1 + dense Gaussian`, `(n,k) = (2^32, 2^8)`
- hidden: `G3 + Pareto impulses`, `(n,k) = (2^40, 2^10)`

For each panel item:

- run Python for a fixed repeated-run budget,
- run C++ for the same budget,
- compare aggregate statistics,
- inspect whether the gap is within tolerance.

This should become the first go/no-go gate for the port.

## Immediate next actions

1. Add the CMake and `pybind11` skeleton under `code/cpp/`.
2. Define the minimal bound module and build instructions.
3. Port shared data structures and hashing first.
4. Add side-by-side Python tests for those kernels.
5. Then move to coding, sketching, and recovery.

## Open design questions

These should be resolved before deep implementation begins.

- What exact C++ standard should be required, likely C++20?
- What index type policy should be used for very large `n` support labels?
- Should dense vectors be exposed to Python as NumPy arrays or copied into C++ containers eagerly?
- Should benchmark drivers remain Python-only during the first full port phase?
- What tolerance bands should define benchmark-level parity in expectation?
- How much cache state should be explicit versus hidden behind module-level singletons?

## Acceptance criteria for the port

The C++ port should be considered successful when all of the following hold:

- the main experiment stack can be executed through the C++ backend,
- the benchmark metrics match the Python reference in expectation on selected repeated-run panels,
- the manuscript signal families and hidden variants are all available,
- the dense full-support tier at large `n` is supported,
- the wall-clock time for the main benchmark is materially reduced,
- and the code remains testable and maintainable enough to support further benchmark expansion.
