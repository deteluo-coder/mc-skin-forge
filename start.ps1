$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "py" }
Write-Host "MC Skin Forge 正在启动：http://127.0.0.1:8765" -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8765"
if ($py -eq "py") {
    & py -3 -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
} else {
    & $py -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
}
