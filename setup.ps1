# Build songmap's venv on Windows: python 3.12 + torch 2.8 + WhisperX + MMS aligner + beat_this.
# Needs uv (https://docs.astral.sh/uv/) and ffmpeg on PATH. Vocal separation uses the stemsep CLI (https://github.com/badwolf-ro/stemsep); without it, pass --vocals.
#
#   .\setup.ps1                                # NVIDIA GPU: requirements-windows.lock (CUDA 12.8)
#   $env:TORCH_BACKEND = "cpu"; .\setup.ps1    # CPU only, even with an NVIDIA GPU
#
# No NVIDIA GPU: requirements.in with CPU torch - everything runs, much slower.
# If PowerShell blocks scripts: powershell -ExecutionPolicy Bypass -File .\setup.ps1
$S = $PSScriptRoot
function Has($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Check { if ($LASTEXITCODE -ne 0) { Write-Host "setup: failed (exit $LASTEXITCODE)" -ForegroundColor Red; exit $LASTEXITCODE } }
if (-not (Has uv)) {
    Write-Host "setup: uv not found. Install it with:" -ForegroundColor Red
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}
if (-not (Has ffmpeg)) { Write-Host "setup: warning - ffmpeg not on PATH (needed): winget install Gyan.FFmpeg" -ForegroundColor Yellow }
if (-not (Has stemsep)) { Write-Host "setup: note - stemsep not on PATH; 'songmap map' will need --vocals" }
$gpu = $false
if (Has nvidia-smi) { nvidia-smi -L *> $null; $gpu = ($LASTEXITCODE -eq 0) }
uv venv --allow-existing --python 3.12 "$S\.venv"; Check
$py = "$S\.venv\Scripts\python.exe"
if ($env:TORCH_BACKEND -eq "cpu" -or -not $gpu) {
    Write-Host "setup: no NVIDIA GPU - installing CPU PyTorch (everything runs, much slower)" -ForegroundColor Yellow
    uv pip install --python $py --torch-backend cpu -r "$S\requirements.in"; Check
} else {
    uv pip install --python $py --extra-index-url https://download.pytorch.org/whl/cu128 `
        --index-strategy unsafe-best-match -r "$S\requirements-windows.lock"; Check
}
Write-Host "done. try: $S\songmap.cmd --help"
