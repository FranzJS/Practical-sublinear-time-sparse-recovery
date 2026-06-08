#!/usr/bin/env bash
set -euo pipefail

# Provision a Codex Cloud environment for this artifact. The script is safe to
# paste into the Codex "Setup Script" field or to run manually from the repo.

log() {
  printf '[setup_codex_cloud] %s\n' "$*"
}

run_as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    log "Skipping privileged command because neither root nor sudo is available: $*"
    return 0
  fi
}

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

export DEBIAN_FRONTEND=noninteractive
export PYTHONPATH="$REPO_ROOT/code/python${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/matplotlib-codex}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

if command -v apt-get >/dev/null 2>&1; then
  log "Installing system build dependencies with apt-get when permitted."
  run_as_root apt-get update
  run_as_root apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    python3.12 \
    python3.12-dev \
    python3.12-venv
fi

PY_RUN=()
if command -v mamba >/dev/null 2>&1; then
  log "Creating or updating conda environment with mamba."
  if mamba env list | awk '{print $1}' | grep -qx 'fast-cs-wiki'; then
    mamba env update -n fast-cs-wiki -f code/python/environment.yaml
  else
    mamba env create -f code/python/environment.yaml
  fi
  PY_RUN=(conda run -n fast-cs-wiki)
elif command -v conda >/dev/null 2>&1; then
  log "Creating or updating conda environment with conda."
  if conda env list | awk '{print $1}' | grep -qx 'fast-cs-wiki'; then
    conda env update -n fast-cs-wiki -f code/python/environment.yaml
  else
    conda env create -f code/python/environment.yaml
  fi
  PY_RUN=(conda run -n fast-cs-wiki)
else
  log "Conda is unavailable; creating .venv with pip-installed equivalents."
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN=python3.12
  else
    PYTHON_BIN=python3
  fi

  "$PYTHON_BIN" -m venv .venv
  # shellcheck disable=SC1091
  . .venv/bin/activate
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install \
    numpy==2.4.4 \
    scipy==1.16.3 \
    pytest==9.0.2 \
    hypothesis==6.151.10 \
    matplotlib==3.10.8
  PY_RUN=(python)
fi

log "Checking Python imports."
"${PY_RUN[@]}" - <<'PY'
import fastcs
import matplotlib
import numpy
import scipy

print("Python core imports: ok")
PY

log "Configuring and building C++ core binaries."
cmake -S code/cpp -B code/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/cpp/build -j"$(nproc)"

log "Running C++ smoke tests."
code/cpp/build/fastcs_cpp_tests

cat <<'EOF_NEXT'
[setup_codex_cloud] Setup complete.
[setup_codex_cloud] Useful follow-up commands:
  PYTHONPATH=code/python python -m pytest code/python/tests
  PYTHONPATH=code/python python scripts/make_figures.py
  PYTHONPATH=code/python python code/python/run_revised_manuscript_benchmark.py --smoke --output-dir results/smoke
EOF_NEXT
