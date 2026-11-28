<#
.SYNOPSIS
  Starts Claude Code with GovAI (through the local GovAI proxy) as its model.

.DESCRIPTION
  Sets the Anthropic environment variables only for this Claude Code run and
  restores them afterwards, so other Claude Code sessions keep using Anthropic.
  Run it from the project folder you want Claude Code to work in, e.g.

      <path-to-general-proxy>\claude-govai.ps1
      <path-to-general-proxy>\claude-govai.ps1 -p "Summarize this repo"

  Any arguments are passed on to `claude`. The proxy must be running (run.ps1).
#>

$ErrorActionPreference = 'Stop'

function Read-EnvValue([string]$Name, [string]$Default = '') {
    # Like the proxy itself: a real environment variable wins over .env.
    $fromEnv = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ($fromEnv) { return $fromEnv }
    $envFile = Join-Path $PSScriptRoot '.env'
    if (Test-Path $envFile) {
        $line = Get-Content $envFile | Where-Object { $_ -match "^\s*$Name\s*=" } | Select-Object -Last 1
        if ($line) {
            $value = ($line -split '=', 2)[1].Trim().Trim('"').Trim("'")
            if ($value) { return $value }
        }
    }
    return $Default
}

$proxyHost = Read-EnvValue 'PROXY_HOST' '127.0.0.1'
if ($proxyHost -eq '0.0.0.0') { $proxyHost = '127.0.0.1' }
$port = Read-EnvValue 'PROXY_PORT' '8787'
$baseUrl = "http://${proxyHost}:${port}"
$model = Read-EnvValue 'GOVAI_DEFAULT_MODEL' ((Read-EnvValue 'GOVAI_MODELS' 'gpt-4o') -split ',')[0].Trim()
$maxTokens = Read-EnvValue 'MAX_TOKENS_CAP' '16384'
if ($maxTokens -eq '0') { $maxTokens = '16384' }
# Claude Code doesn't know GovAI's model, so tell it the real context window;
# otherwise it assumes 200k tokens and compacts the conversation too late.
$contextTokens = Read-EnvValue 'MODEL_CONTEXT_TOKENS' '128000'
# A key the proxy accepts: PROXY_API_KEY, or the Router's API_KEY.
$token = Read-EnvValue 'PROXY_API_KEY' (Read-EnvValue 'API_KEY' '')
if (-not $token) {
    Write-Host 'Set PROXY_API_KEY (or API_KEY) in .env: the proxy refuses requests without a key.' -ForegroundColor Red
    exit 1
}

try {
    $null = Invoke-RestMethod "$baseUrl/health" -TimeoutSec 5
} catch {
    Write-Host "The GovAI proxy is not answering at $baseUrl. Start it first with run.ps1." -ForegroundColor Red
    exit 1
}

$settings = [ordered]@{
    ANTHROPIC_BASE_URL                       = $baseUrl
    ANTHROPIC_AUTH_TOKEN                     = $token
    ANTHROPIC_API_KEY                        = $null   # make sure Claude Code uses the token above
    ANTHROPIC_MODEL                          = $model
    ANTHROPIC_DEFAULT_OPUS_MODEL             = $model
    ANTHROPIC_DEFAULT_SONNET_MODEL           = $model
    ANTHROPIC_DEFAULT_HAIKU_MODEL            = $model
    CLAUDE_CODE_SUBAGENT_MODEL               = $model
    CLAUDE_CODE_MAX_OUTPUT_TOKENS            = $maxTokens
    CLAUDE_CODE_MAX_CONTEXT_TOKENS           = $contextTokens
    MAX_THINKING_TOKENS                      = '0'      # GovAI has no extended thinking
    DISABLE_PROMPT_CACHING                   = '1'      # GovAI has no prompt caching
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'      # no telemetry, error reports or update checks
}

$saved = @{}
foreach ($name in $settings.Keys) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
}

try {
    Write-Host "Claude Code -> GovAI proxy at $baseUrl (model $model)" -ForegroundColor Cyan
    # Claude Code writes warnings to stderr; don't let PowerShell treat them as fatal.
    $ErrorActionPreference = 'Continue'
    & claude @args
    $code = $LASTEXITCODE
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}
exit $code
