# Installation complete : environnement Python + import automatique des modeles et des pieces.
# Usage (depuis la racine du projet) : powershell -ExecutionPolicy Bypass -File ml\setup.ps1
$ErrorActionPreference = "Stop"
$ml = $PSScriptRoot
$venv = Join-Path $ml ".venv"
$py = Join-Path $venv "Scripts\python.exe"

function Invoke-Step {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Echec : $Exe $($Arguments -join ' ')" }
}

if (-not (Test-Path $py)) {
    Write-Host "==> Environnement Python 3.12"
    Invoke-Step "py" @("-3.12", "-m", "venv", $venv)
}
Invoke-Step $py @("-m", "pip", "install", "--upgrade", "pip")

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "==> GPU NVIDIA detecte : PyTorch CUDA 12.6 + onnxruntime-gpu"
    $index = "https://download.pytorch.org/whl/cu126"
    $ort = "onnxruntime-gpu>=1.21,<1.27"
} else {
    Write-Host "==> Pas de GPU NVIDIA : PyTorch CPU + onnxruntime"
    $index = "https://download.pytorch.org/whl/cpu"
    $ort = "onnxruntime>=1.21"
}
Invoke-Step $py @("-m", "pip", "install", "torch>=2.6,<2.10", "torchvision", "--index-url", $index)
Invoke-Step $py @("-m", "pip", "install", "-r", (Join-Path $ml "requirements.txt"), $ort)

Write-Host "==> Import des modeles et des pieces"
Invoke-Step $py @((Join-Path $ml "brick.py"), "assets")

Write-Host ""
Write-Host "Termine. Suite : ml\.venv\Scripts\python ml\brick.py --help"
