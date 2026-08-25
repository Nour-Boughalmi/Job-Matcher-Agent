# Script PowerShell de lancement — supprime les faux NativeCommandError d'uvicorn
# Uvicorn écrit ses logs INFO sur stderr, ce que PowerShell interprète à tort comme des erreurs

$ErrorActionPreference = 'SilentlyContinue'

Write-Host ""
Write-Host "  AI CV Agent - Demarrage du serveur..." -ForegroundColor Cyan
Write-Host "  http://localhost:8000" -ForegroundColor Green
Write-Host ""

# Activer le venv si présent
if (Test-Path "venv\Scripts\Activate.ps1") {
    . "venv\Scripts\Activate.ps1"
}

# Lancer via Python (pas via CLI uvicorn) pour éviter les NativeCommandError
python run.py
