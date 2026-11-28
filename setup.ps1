$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$venvPath = Join-Path $projectRoot ".venv"
$requirementsPath = Join-Path $projectRoot "requirements.txt"
$frontendPath = Join-Path $projectRoot "frontend"

if (-not (Test-Path -LiteralPath $requirementsPath)) {
    throw "requirements.txt was not found in $projectRoot"
}

if (-not (Test-Path -LiteralPath $venvPath)) {
    Write-Host "Creating Python virtual environment..."
    py -m venv $venvPath
}

$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
if (-not (Test-Path -LiteralPath $activateScript)) {
    throw "The virtual environment was created without an activation script."
}

. $activateScript

Write-Host "Installing Python requirements..."
python -m pip install --upgrade pip
python -m pip install -r $requirementsPath

if (-not (Test-Path -LiteralPath (Join-Path $frontendPath "package.json"))) {
    throw "frontend/package.json was not found in $projectRoot"
}

Write-Host "Installing frontend dependencies..."
Push-Location $frontendPath
try {
    npm install
}
finally {
    Pop-Location
}

Write-Host "Environment ready and active: $venvPath"
