param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYINSTALLER_CONFIG_DIR = Join-Path $projectRoot "tmp\pyinstaller-cache"
Push-Location $projectRoot
try {
    $engineBase = (& $Python -c "import sys; print(sys.base_prefix)").Trim()
    if ($LASTEXITCODE -ne 0) { throw "Cannot locate Python base runtime" }
    # Resolve the Conda DLLs when building from a venv based on that runtime.
    $env:PATH = "$engineBase\Library\bin;$engineBase\DLLs;$engineBase;" + $env:PATH
    & $Python -m PyInstaller --noconfirm --clean --onedir --windowed `
        --name K230BenchDesktop --paths src `
        --distpath dist --workpath tmp/desktop-build --specpath tmp `
        --exclude-module numpy --exclude-module onnx --exclude-module onnxruntime `
        --exclude-module torch --exclude-module ultralytics --exclude-module nncase `
        --exclude-module cv2 --exclude-module yaml --exclude-module pytest --exclude-module PySide6 `
        scripts/desktop_entry.py
    if ($LASTEXITCODE -ne 0) { throw "Desktop build failed" }
    Copy-Item -LiteralPath (Join-Path $projectRoot "LICENSE") -Destination (Join-Path $projectRoot "dist\K230BenchDesktop\LICENSE.txt")
    Copy-Item -LiteralPath (Join-Path $projectRoot "assets\desktop\README.txt") -Destination (Join-Path $projectRoot "dist\K230BenchDesktop\README.txt")
    if (Test-Path -LiteralPath "$engineBase\LICENSE.txt") {
        Copy-Item -LiteralPath "$engineBase\LICENSE.txt" -Destination (Join-Path $projectRoot "dist\K230BenchDesktop\PYTHON-LICENSE.txt")
    }
    Write-Output "Built: $projectRoot\dist\K230BenchDesktop\K230BenchDesktop.exe"
}
finally { Pop-Location }
