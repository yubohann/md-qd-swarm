[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]] $PythonArgs
)

$ErrorActionPreference = "Stop"

$defaultPython = "C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe"
$pythonExe = if ($env:ISAACLAB_PYTHON) { $env:ISAACLAB_PYTHON } else { $defaultPython }

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Isaac Lab Python was not found: $pythonExe. Set ISAACLAB_PYTHON explicitly."
}

$resolvedPython = (& $pythonExe -c "import pathlib,sys; print(pathlib.Path(sys.executable).resolve())").Trim()
if ($LASTEXITCODE -ne 0 -or $resolvedPython -ne (Resolve-Path -LiteralPath $pythonExe).Path) {
    throw "Isaac Lab Python identity check failed: expected $pythonExe, got $resolvedPython"
}

& $pythonExe -c "from isaaclab.app import AppLauncher"
if ($LASTEXITCODE -ne 0) {
    throw "Refusing to run: $pythonExe cannot import isaaclab.app.AppLauncher."
}

& $pythonExe @PythonArgs
exit $LASTEXITCODE
