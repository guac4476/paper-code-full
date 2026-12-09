#!/usr/bin/env bash
# Installs dependencies in the right order and checks the environment.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
if command -v nvidia-smi >/dev/null 2>&1; then
  # vLLM first: it brings a torch build that matches it
  $PY -m pip install "vllm>=0.6" || echo "[install] vLLM could not be installed; the reasoning head will use transformers (slower)"
fi
$PY -m pip install -r requirements.txt
$PY -m grace.doctor
