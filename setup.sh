#!/usr/bin/env bash
# Build songmap's venv: python 3.12 + torch 2.8 + WhisperX + MMS aligner + beat_this.
# Needs uv (https://docs.astral.sh/uv/) and ffmpeg on PATH. Vocal separation is done by the stemsep CLI (its own venv, torch 2.11 - it cannot share this
# one); without it, pass --vocals.
#
#   ./setup.sh                        # picks the install for this machine (below)
#   TORCH_BACKEND=cu128 ./setup.sh    # force a torch build (cu128 is required for RTX 50-series / sm_120)
#   TORCH_BACKEND=cpu ./setup.sh      # CPU only, even with an NVIDIA GPU
#   LOCK=0 ./setup.sh                 # Linux + NVIDIA: resolve from requirements.in and rewrite the lock
#
# Linux (or WSL2) + NVIDIA GPU: requirements.lock. macOS 14+ on Apple Silicon: requirements-macos.lock.
# No NVIDIA GPU: requirements.in with CPU torch - everything runs, much slower. Windows: setup.ps1.
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v uv >/dev/null || { echo "setup: uv not found - https://docs.astral.sh/uv/" >&2; exit 1; }
command -v ffmpeg >/dev/null || echo "setup: warning - ffmpeg not on PATH (needed)" >&2
command -v stemsep >/dev/null || echo "setup: note - stemsep not on PATH; 'songmap map' will need --vocals" >&2
has_nvidia() { command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; }
uv venv --allow-existing --python 3.12 "$S/.venv"
PY="$S/.venv/bin/python"
if [ "$(uname -s)" = Darwin ]; then
  uv pip install --python "$PY" -r "$S/requirements-macos.lock"
elif [ "${TORCH_BACKEND:-}" = cpu ] || ! has_nvidia; then
  echo "setup: no NVIDIA GPU - installing CPU PyTorch (everything runs, much slower)" >&2
  uv pip install --python "$PY" --torch-backend=cpu -r "$S/requirements.in"
elif [ "${LOCK:-1}" = 0 ]; then
  uv pip install --python "$PY" --torch-backend="${TORCH_BACKEND:-auto}" -r "$S/requirements.in"
  uv pip freeze --python "$PY" > "$S/requirements.lock"
else
  uv pip install --python "$PY" --torch-backend="${TORCH_BACKEND:-auto}" -r "$S/requirements.lock"
fi
echo "done. try: $S/songmap --help"
