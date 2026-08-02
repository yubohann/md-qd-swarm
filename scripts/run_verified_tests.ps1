[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
)

$ErrorActionPreference = 'Stop'

$defaultPython = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
$python = if ($env:ISAACLAB_PYTHON) { $env:ISAACLAB_PYTHON } else { $defaultPython }

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "IsaacLab Python was not found: $python. Set ISAACLAB_PYTHON to the intended interpreter."
}

& $python -c "import sys; import pytest; from isaaclab.app import AppLauncher; print(sys.executable)"
if ($LASTEXITCODE -ne 0) {
    throw "Refusing to run tests: $python is missing pytest or IsaacLab AppLauncher."
}

& $python -m pytest @PytestArgs
exit $LASTEXITCODE
