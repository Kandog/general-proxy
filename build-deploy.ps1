<#
.SYNOPSIS
  Builds the IIS deployment zip in dist\ (server files only, never .env).

.DESCRIPTION
  Runs the tests first (skip with -SkipTests), then packs:
    govai_proxy\*.py, web.config, iis-setup.ps1, requirements.txt,
    oracle-schema.sql, .env.example, README.md and an empty logs\ folder.
  Copy .env to the server separately: it holds the live keys and passwords.

.EXAMPLE
  .\build-deploy.ps1
  .\build-deploy.ps1 -SkipTests
#>
param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (-not $SkipTests) {
    & $python -m pytest -q
    if ($LASTEXITCODE -ne 0) { Write-Host 'Tests failed; no zip built.' -ForegroundColor Red; exit 1 }
}

$stamp = Get-Date -Format 'yyyy-MM-dd-HHmm'
$stage = Join-Path ([IO.Path]::GetTempPath()) "general-proxy-$stamp"
$out = Join-Path $PSScriptRoot "dist\general-proxy-server-$stamp.zip"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$stage\govai_proxy", "$stage\logs", (Split-Path $out) | Out-Null

Copy-Item govai_proxy\*.py "$stage\govai_proxy\"
foreach ($f in 'web.config', 'iis-setup.ps1', 'requirements.txt', 'oracle-schema.sql', '.env.example', 'README.md') {
    Copy-Item $f $stage
}
# Compress-Archive leaves out empty folders; keep logs\ with a placeholder.
Set-Content -Encoding ascii "$stage\logs\README.txt" 'The proxy writes proxy.log / proxy.err here. The IIS app pool needs write access.'

if (Test-Path "$stage\.env") { throw '.env must never be in the deployment zip' }
Compress-Archive -Path "$stage\*" -DestinationPath $out -Force
Remove-Item -Recurse -Force $stage
Write-Host "Built $out" -ForegroundColor Green
Write-Host 'On the server: unzip over the site folder, copy .env separately, pip install -r requirements.txt, recycle the app pool.'
