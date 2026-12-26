$ErrorActionPreference = 'Stop'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot 'mpl'
$env:MPLBACKEND = 'Agg'
$env:NUMBA_CACHE_DIR = Join-Path $PSScriptRoot 'numba_cache'
$python = 'H:\miniconda3\envs\sr311\python.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -B .\verify_selected.py r2 r4 --check
    if ($LASTEXITCODE -ne 0) { throw 'Terminal z1965 audit failed' }
} finally {
    Pop-Location
}
