param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

function Invoke-Python {
    param([string]$Executable, [string[]]$Arguments)
    $PreviousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Executable @Arguments
    $ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousPreference
    if ($ExitCode -ne 0) { throw "Python command failed with exit code $ExitCode" }
}

Invoke-Python -Executable $Python -Arguments @('-c', 'import sys,struct; assert sys.platform == "win32"; assert sys.version_info[:2] == (3, 12); assert struct.calcsize("P") == 8')
Invoke-Python -Executable $Python -Arguments @('-m', 'venv', '.build-venv')
$BuildPython = Join-Path $PWD '.build-venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PIP_CACHE_DIR = Join-Path $PWD 'build\cache'
New-Item -ItemType Directory -Force -Path 'build\logs' | Out-Null
Start-Transcript -Path "build\logs\windows-build-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
Invoke-Python -Executable $BuildPython -Arguments @('-m', 'pip', 'install', '--upgrade', 'pip')
Invoke-Python -Executable $BuildPython -Arguments @('-m', 'pip', 'install', '-c', 'packaging/constraints-runtime.txt', '-e', '.', '-r', 'packaging/requirements-native.txt')
Invoke-Python -Executable $BuildPython -Arguments @('-m', 'pip', 'check')
Invoke-Python -Executable $BuildPython -Arguments @('-c', 'from PySide6 import QtCore; print(QtCore.qVersion())')
$Commit = if (Test-Path SOURCE_COMMIT) { (Get-Content SOURCE_COMMIT -Raw).Trim() } elseif (Test-Path .git) { (git rev-parse HEAD).Trim() } else { 'unknown' }
Invoke-Python -Executable $BuildPython -Arguments @('packaging/build_native.py', '--model', 'assets/hand_landmarker.task', '--source-commit', $Commit)
Stop-Transcript
Write-Output 'Build complete. Open dist\native\EMGDesktop\EMGDesktop.exe.'
