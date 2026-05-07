# fastcs C++ benchmark port

This directory contains the native C++ port of the benchmark-relevant `fastcs` experiment stack.
The final fast path is the native executable, not Python orchestration.

## Build

```bash
cmake -S code/cpp -B code/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/cpp/build -j
```

## Smoke tests

```bash
code/cpp/build/fastcs_cpp_tests
```


Benchmark signal norms use the manuscript analytical RMS calibration `1 / sqrt(1 + rho^2)`. The native runner no longer spends setup time on Monte Carlo calibration batches.

## Native benchmark runner

Single manuscript-style condition:

```bash
code/cpp/build/fastcs_cpp_benchmark \
  --tier full-support \
  --family c1-power-law-tail \
  --family-parameter 0.2 \
  --noise dense-gaussian \
  --rho 0.1 \
  --n 16384 \
  --k 32 \
  --trials 2
```

The C++ RNG is intentionally not NumPy-compatible. Correctness is by structural and statistical parity, not seed-identical trials.
