# Launch both FreshVision AI Flask backend (port 5000) and React Vite frontend (port 5173)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

Write-Host "Starting FreshVision AI Flask backend on http://127.0.0.1:5000 ..." -ForegroundColor Green
$backend = Start-Process -FilePath $pythonExe -ArgumentList "app.py" -WorkingDirectory $root -PassThru

Write-Host "Starting FreshVision AI React frontend on http://localhost:5173 ..." -ForegroundColor Green
$frontendDir = Join-Path $root "frontend"
$frontend = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory $frontendDir -PassThru

Write-Host "Both services launched. Press Ctrl+C or close windows to stop." -ForegroundColor Cyan
Wait-Process -Id $backend.Id, $frontend.Id
