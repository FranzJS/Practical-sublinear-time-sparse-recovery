# Data

This directory contains the curated benchmark output tables used by the paper.

## Inclusion Policy

Included:

- consolidated trial-level CSV tables,
- condition-level summary tables,
- benchmark plans and run metadata,
- umbrella summary JSON files.

Excluded:

- per-chunk stdout and stderr logs,
- transient chunk directories,
- native build products,
- private wiki/manuscript working files.

The excluded files are useful for local debugging but are not needed to
understand or reproduce the paper-level numerical summaries.

## Layout

```text
revised-manuscript-benchmark/
  data/
    umbrella-plan.json
    umbrella-summary.json
    *.summary.json
  phases/
    fischer2025-full-manuscript/data/
      condition-summary.csv
      trials.csv.gz
      benchmark-plan.json
      benchmark-label.json
      chunks.csv
      progress.json
    gaussian-cosamp-full-support/data/
      summary.csv
      trials.csv.gz
      run-metadata.json
      run-summary.json
    gaussian-cosamp-runtime-scaling/data/
      summary.csv
      trials.csv.gz
      run-metadata.json
      run-summary.json
```

The WHPSR `trials.csv.gz` table contains the full manuscript phase, including
main full-support rows, main embedded rows, c1 appendix rows, and diagnostic
rows. The recovery-summary plotting script filters the main four-family grids
used by the headline figures.

## License

The benchmark data in this directory are licensed under CC BY 4.0. See
`../LICENSE-DATA.md`.
