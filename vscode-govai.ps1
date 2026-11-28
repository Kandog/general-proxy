<#
.SYNOPSIS
  Turns the GovAI proxy on or off for the Claude Code VS Code extension.

.DESCRIPTION
  vscode-govai.ps1 on      # extension uses GovAI via the proxy (settings from .env)
  vscode-govai.ps1 off     # back to your normal Claude login
  vscode-govai.ps1 status

  Edits only a marked block in your VS Code user settings.json (a backup is
  saved next to it as settings.json.govai-backup). Reload VS Code afterwards.
  The Claude Code CLI and desktop app are not affected.
#>
param([ValidateSet('on', 'off', 'status')][string]$Action = 'status')

Push-Location $PSScriptRoot
try {
    & "$PSScriptRoot\.venv\Scripts\python.exe" -m govai_proxy.vscode_setup $Action --env-file "$PSScriptRoot\.env"
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
