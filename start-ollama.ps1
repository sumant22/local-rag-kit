<#
.SYNOPSIS
    Start an Ollama server for this project.

.DESCRIPTION
    Model folder, in order of precedence:
      1. -ModelsDir parameter
      2. OLLAMA_MODELS environment variable (set it once per machine)
      3. Ollama's default folder (%USERPROFILE%\.ollama\models)
    Fails with a clear message if Ollama is not installed or port 11434 is already in use.

.EXAMPLE
    .\start-ollama.ps1
    .\start-ollama.ps1 -ModelsDir D:\models\ollama
#>
param(
    [string]$ModelsDir = $env:OLLAMA_MODELS
)

$ErrorActionPreference = 'Stop'

# Find ollama.exe: PATH first, then the default per-user install location.
$command = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaExe = if ($command) { $command.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe' }
if (-not (Test-Path -LiteralPath $ollamaExe)) {
    throw "Ollama was not found (PATH or $ollamaExe). Install Ollama for Windows, then run this script again."
}

# Only one server can listen on the port; the desktop app often holds it with a different model folder.
$listener = Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $owner = (Get-Process -Id $listener[0].OwningProcess -ErrorAction SilentlyContinue).ProcessName
    throw "Port 11434 is already in use by '$owner' (PID $($listener[0].OwningProcess)). Quit the Ollama desktop app from the tray (or stop that process), then run this script again."
}

if ($ModelsDir) {
    if (-not (Test-Path -LiteralPath $ModelsDir)) {
        throw "Model folder not found: $ModelsDir"
    }
    $env:OLLAMA_MODELS = $ModelsDir
    Write-Host "Ollama model folder: $ModelsDir"
} else {
    Write-Host "Ollama model folder: default ($env:USERPROFILE\.ollama\models). Set OLLAMA_MODELS or pass -ModelsDir to use another folder."
}

& $ollamaExe serve
