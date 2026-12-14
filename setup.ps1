$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot ".uv-cache"
$env:CUPY_CACHE_DIR = Join-Path $PSScriptRoot ".cuda"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot ".python"
if (!(Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE) { throw "Python environment setup failed" }
}
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if ($LASTEXITCODE) { throw "Renderer dependency installation failed" }
uv pip install --python .venv\Scripts\python.exe "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE) { throw "PyTorch installation failed" }
.venv\Scripts\python.exe -c "import torch, cupy; print(torch.cuda.get_device_name()); print(cupy.ones(1)+1)"
if ($LASTEXITCODE) { throw "CUDA runtime check failed" }
