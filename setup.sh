#!/usr/bin/env bash
# Build songmap's venv: python 3.12 + torch 2.8 + WhisperX + MMS aligner + beat_this.
# Needs uv (https://docs.astral.sh/uv/) and ffmpeg on PATH. Vocal separation is done by the
# stemsep CLI (its own venv, torch 2.11 - it cannot share this one); without it, pass --vocals.
#
#   ./setup.sh                        # torch build matching your NVIDIA driver
#   TORCH_BACKEND=cu128 ./setup.sh    # force one (cu128 is required for RTX 50-series / sm_120)
#   LOCK=0 ./setup.sh                 # resolve from requirements.in instead of the lock
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v uv >/dev/null || { echo "setup: uv not found - https://docs.astral.sh/uv/" >&2; exit 1; }
command -v ffmpeg >/dev/null || echo "setup: warning - ffmpeg not on PATH (needed)" >&2
command -v stemsep >/dev/null || echo "setup: note - stemsep not on PATH; 'songmap map' will need --vocals" >&2
uv venv --allow-existing --python 3.12 "$S/.venv"
REQ="$S/requirements.lock"; [ "${LOCK:-1}" = 0 ] || [ ! -s "$REQ" ] && REQ="$S/requirements.in"
uv pip install --python "$S/.venv/bin/python" --torch-backend="${TORCH_BACKEND:-auto}" -r "$REQ"
[ "$REQ" = "$S/requirements.in" ] && uv pip freeze --python "$S/.venv/bin/python" > "$S/requirements.lock"
echo "done. try: $S/songmap --help"
