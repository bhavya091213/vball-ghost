# Final full run: pose -> build_samples -> train_models -> run_analysis.
# Run AFTER the full court run (with the l-spike label fix in run_court.py) has finished.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\python.exe"
$logs = "D:\Data\vball-ghost-defender\derived\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $repo

function Invoke-Stage([string]$name, [string[]]$cmd) {
    $log = Join-Path $logs "$name.log"
    $t = Get-Date
    Write-Host "== $name -> $log"
    & $py @cmd *>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
    "{0}: {1:N0}s" -f $name, ((Get-Date) - $t).TotalSeconds | Tee-Object -Append -FilePath (Join-Path $logs "timings.log")
}

Invoke-Stage "1_pose"          @("scripts\run_pose.py", "--only-with-court")
Invoke-Stage "2_build_samples" @("scripts\build_samples.py", "--only-with-court")
Invoke-Stage "3_train_models"  @("scripts\train_models.py")
Invoke-Stage "4_run_analysis"  @("scripts\run_analysis.py")
