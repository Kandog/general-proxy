<#
.SYNOPSIS
  One-time IIS setup for the GovAI proxy site. Run in an ELEVATED PowerShell on the server.

.DESCRIPTION
  1. Checks the IIS URL Rewrite and HttpPlatformHandler modules are installed.
  2. Allows the HTTP_X_REAL_IP server variable at server level, so web.config's
     rewrite rule can pass the real client IP to the app (without this the rule
     fails with "500.50 URL Rewrite Module Error").
  3. Installs the Python packages into the virtual environment.
  4. Creates the logs folder and gives the site's app pool write access to it.

  Re-running it is safe.

.EXAMPLE
  .\iis-setup.ps1 -SitePath F:\APPS\Router -Python F:\APPS\.venv\Scripts\python.exe -AppPool Router
#>
param(
    [string]$SitePath = 'F:\APPS\Router',
    [string]$Python = 'F:\APPS\.venv\Scripts\python.exe',
    [string]$AppPool = ''
)
$ErrorActionPreference = 'Stop'
$inetsrv = Join-Path $env:windir 'System32\inetsrv'
$appcmd = Join-Path $inetsrv 'appcmd.exe'

# 1. modules
if (-not (Test-Path (Join-Path $inetsrv 'rewrite.dll'))) {
    Write-Error 'IIS URL Rewrite module is not installed: https://www.iis.net/downloads/microsoft/url-rewrite'
}
if (-not (Test-Path (Join-Path $inetsrv 'httpPlatformHandler.dll'))) {
    Write-Error 'HttpPlatformHandler is not installed: https://www.iis.net/downloads/microsoft/httpplatformhandler'
}

# 2. server variable for the client IP
$existing = & $appcmd list config -section:system.webServer/rewrite/allowedServerVariables
if ($existing -match 'HTTP_X_REAL_IP') {
    Write-Host 'HTTP_X_REAL_IP is already allowed.'
} else {
    & $appcmd set config -section:system.webServer/rewrite/allowedServerVariables /+"[name='HTTP_X_REAL_IP']" /commit:apphost
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host 'Allowed HTTP_X_REAL_IP at server level.'
}

# 3. Python packages
if (Test-Path $Python) {
    & $Python -m pip install -r (Join-Path $SitePath 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Warning "Python not found at $Python - create the venv and install requirements.txt yourself."
}

# 4. logs and data folders writable by the app pool (data\settings.json is
#    written by /admin and holds keys: only the app pool and admins may read it)
foreach ($dir in 'logs', 'data') {
    $path = Join-Path $SitePath $dir
    New-Item -ItemType Directory -Force $path | Out-Null
    if ($AppPool) {
        & icacls $path /grant "IIS AppPool\${AppPool}:(OI)(CI)M" | Out-Null
        Write-Host "Granted IIS AppPool\$AppPool modify access to $path."
    }
}
if ($AppPool) {
    # data\: no inherited access (e.g. BUILTIN\Users), only SYSTEM, Administrators and the app pool.
    $data = Join-Path $SitePath 'data'
    & icacls $data /inheritance:r /grant:r "SYSTEM:(OI)(CI)F" "Administrators:(OI)(CI)F" "IIS AppPool\${AppPool}:(OI)(CI)M" | Out-Null
    Write-Host "Restricted $data to SYSTEM, Administrators and the app pool."
} else {
    Write-Host 'Pass -AppPool <name> to give the app pool write access to logs and data.'
}

Write-Host ''
Write-Host 'Done. Check .env in the site folder (GOVAI_API_KEY, API_KEY, AI_ENDPOINT, ORACLE_*),'
Write-Host 'then recycle the app pool (or run iisreset). Logs: logs\proxy.log, logs\proxy.err, logs\stdout*.'
Write-Host ''
Write-Host 'Optional: the API also accepts ?api_key=, which IIS writes to its own W3C log in clear text.'
Write-Host 'Clients that can send a header should; or remove cs-uri-query from the site''s logged fields.'
