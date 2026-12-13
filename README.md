# general-proxy

One proxy, two backends, with OpenAI- and Anthropic-compatible APIs in front of both:

- **GovAI** (`gpt-5`): GovAI's chat API has no tool calling, accepts text only and has no Anthropic
  endpoint. The proxy translates requests so agents and VS Code extensions (Cline, Roo Code,
  Continue, Claude Code, the OpenAI/Anthropic SDKs) can use it.
- **Local AI** (any other model): an OpenAI-compatible server such as LM Studio, passed through
  unchanged.

It runs locally or under IIS. It checks an API key on every request, logs the real client IP, and
writes one usage row per chat request to Oracle. Reporting on those rows is a separate dashboard
service.

```
                                     model in GOVAI_MODELS (gpt-5)
Cline / SDK ---OpenAI--->  \        +--> translated --> GovAI  https://ca.govai.com/api/chat/completions
                            Proxy --+
Claude Code -Anthropic-->  /        +--> any other model / other /v1 path --> local AI  http://127.0.0.1:8080/v1
                             |                                              (LM Studio, passed through unchanged)
                             +--> API key check, client IP, usage row in Oracle
```

## Routing

| Request | Goes to |
|---|---|
| `POST /v1/chat/completions` or `/v1/messages` with `"model"` in `GOVAI_MODELS` | **GovAI**, translated (see below) |
| the same with any other model | **local AI** (`AI_ENDPOINT`), bytes unchanged, so local models keep native tool calling |
| any other `/v1/...` path (`/v1/embeddings`, `/v1/completions`, ...) | local AI, unchanged |
| `GET /v1/models` | GovAI models plus the local server's models |
| `POST /v1/messages/count_tokens` | answered by the proxy (estimate) |

Local requests for Anthropic `/v1/messages` need a local server that speaks that API. Recent
LM Studio and llama.cpp builds do.

## What the GovAI translation fixes

| GovAI limitation (from GovAI's API document) | What the proxy does |
|---|---|
| `messages[].content` must be a string | Flattens content arrays to text; images and files become a short placeholder |
| No `tools` / `tool_calls` | **Emulates tool calling**: tools are described in the system prompt, and `<tool_call>{...}</tool_call>` replies are parsed back into OpenAI `tool_calls` / Anthropic `tool_use` blocks (streaming included) |
| `role: "tool"` without ids | Tool results are sent as `<tool_result>` text in a user message |
| `stop` is a single string, no `stream_options`, etc. | Strips or converts unsupported parameters; `max_tokens` → `max_completion_tokens` (capped) |
| No Anthropic API | `POST /v1/messages` (streaming + non-streaming) |
| Hidden municipal-assistant system prompt | `SYSTEM_PREFIX` opens the proxy's system prompt |

## Admin page (`/admin`)

Endpoints, models, keys and the other runtime settings are edited on `/admin`, without a restart:

- **Endpoints:** any number. Each has a name, a kind, a URL, an API key, the models it serves, and
  options. **GovAI (translated)** endpoints get the GovAI translation: text only, emulated tools,
  Anthropic API, max tokens, always-stream, system prompt prefix, timeout fallback.
  **OpenAI-compatible** endpoints (LM Studio, llama.cpp, another proxy) are passed through unchanged,
  with their own key header and timeouts. A request goes to the enabled endpoint that lists its
  model. One OpenAI-compatible endpoint is the **default**, for every other model and every other
  `/v1` path. **Test connection** checks a saved endpoint live.
- **Client API keys:** add or remove the keys clients use.
- **General:** CORS, trusted proxies, request size limit, recording failed requests, prompt preview
  in the log, full GovAI logging, and HTTPS trust (Windows store or a CA bundle).

Saving checks the settings first (valid URLs, unique names, no model on two endpoints, one
default, at least one client key) and refuses with the reasons if anything is wrong. Requests
already running finish on the old settings. `proxy.log` gets a line naming what changed, never
the values.

**Where settings live:** `data/settings.json`. On first start it is created from `.env`, so an
existing deployment behaves the same. From then on, edit runtime settings on the page; the same
values in `.env` are ignored, and the startup log says which. The previous version is kept as
`settings.json.bak`. The file holds keys: `iis-setup.ps1` limits the `data` folder to SYSTEM,
Administrators and the app pool. `web.config` never serves it, and it is not in git or the zip.

**Access** (set in `.env`, not on the page):
- `ADMIN_PASSWORD`: HTTP Basic login, any user name. If it's empty, `/admin` doesn't exist (404).
- `ADMIN_ALLOWED_IPS`: client IPs or networks allowed in. The default is the machine itself only;
  everyone else gets 404. Under IIS this is the real client IP from `X-Real-IP`.
- Failed logins are limited to 10 per minute per IP. Saving needs the form's own token, so another
  website can't submit changes through a browser that is logged in. Secrets are never sent to the
  browser: the page shows the last 4 characters, and a blank key field keeps the stored key.

`claude-govai.ps1` and `vscode-govai.ps1` still read `PROXY_API_KEY` from `.env`. If you remove
that key on `/admin`, put one of the remaining keys in `.env` for them.

## Security, client IP and usage (from the Router)

- **API key required** on every `/v1` request: `X-API-KEY` / `x-api-key`, `Authorization: Bearer`,
  or `?api_key=`. Both `API_KEY` (Router clients) and `PROXY_API_KEY` (Claude Code launchers) are
  accepted. With neither set, everything is refused. The client's key is never sent upstream.
  The GovAI token is always `GOVAI_API_KEY`, and the local server gets `AI_API_KEY` if one is set.
- **Client IP:** under IIS, web.config copies the real address into `X-Real-IP`. That header is
  trusted only from `TRUSTED_PROXIES` (loopback, i.e. IIS). Client-sent `X-Forwarded-For` etc. are
  ignored. Without the header, the IP is recorded as `unknown`.
- **Usage:** every chat request (GovAI or local, streamed or not) becomes one row in the Oracle
  table `AI_REQUEST_USAGE` (`oracle-schema.sql`) when it finishes, including when the client
  disconnects. A row holds the client IP, model, endpoint, status, tokens, latency, finish reason and
  whether it streamed. Tokens come from the upstream's `usage`. A stream that reported none is
  stored with `usage_known = 0` and empty token columns. Rows are written off the request path, so
  a slow or down database never affects a response. Rows older than `USAGE_RETENTION_DAYS` are
  pruned. Columns: see `oracle-schema.sql`.
- **When Oracle is down:** if a row can't be written (database or network down, or Oracle
  refusing it), it's appended to `data\usage-pending.jsonl`, one JSON row per line, with the
  request's own timestamp. After the next row that does reach Oracle, the saved rows are sent to
  Oracle oldest first (up to 500 at a time) and removed from the file. So the table ends up complete
  and your dashboard sees the outage's traffic at the right times. `proxy.log` notes when saving
  starts and how many rows were sent. The file stops growing at `USAGE_PENDING_MAX_MB` (100 MB,
  roughly 300,000 rows); after that, rows are dropped with an error in the log. With no
  `ORACLE_DSN` at all, nothing is saved.
- **Logs:** `logs/proxy.log` (daily rotation, `LOG_RETENTION_DAYS`) and `logs/proxy.err`. Each
  request line includes `[client IP]`, the model, the route (govai/local) and the start of the last
  user message (`LOG_PROMPT_PREVIEW`, 0 to turn off). A `done` line gives status, tokens and latency.

## Repository contents

| Path | What it is |
|---|---|
| `govai_proxy/` | The proxy (FastAPI). Start it with `python -m govai_proxy` |
| `tests/` | Tests, using a fake GovAI, a fake local AI and a fake usage store |
| `.env.example` | Every setting, documented. Copy it to `.env` (never committed) |
| `run.ps1` | Start the proxy locally |
| `web.config`, `iis-setup.ps1` | IIS hosting and the one-time server setup |
| `build-deploy.ps1` | Run the tests, then build the server zip in `dist\` (without `.env`) |
| `oracle-schema.sql` | The usage table and its indexes |
| `data/settings.json` | Runtime settings written by `/admin` (created on first start; not in git) |
| `claude-govai.ps1` | Start the Claude Code CLI against the proxy |
| `vscode-govai.ps1` | Point the Claude Code VS Code extension at the proxy, or back |

## Run locally

```powershell
git clone https://github.com/Kandog/general-proxy.git
cd general-proxy
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env        # GOVAI_API_KEY, PROXY_API_KEY or API_KEY, AI_ENDPOINT, ORACLE_*
.\run.ps1           # or: .venv\Scripts\python.exe -m govai_proxy
```

It listens on `http://127.0.0.1:8787`. Run this way (without IIS), client IPs are recorded as
`unknown`, because there is no IIS in front to name them.

## Run under IIS

The server needs IIS with the **URL Rewrite** and **HttpPlatformHandler** modules, plus Python.

1. On your PC, run `.\build-deploy.ps1`. It runs the tests and writes
   `dist\general-proxy-server-<date>.zip`, which holds the server files only. Unzip it into the site
   folder. `web.config` assumes `F:\APPS\Router` and the venv `F:\APPS\.venv`; edit the four
   `F:\APPS\...` paths in `web.config` if yours differ.
2. Copy `.env` to the site folder separately: it holds the live keys and is never in the zip.
   See `.env.example` for every setting.
3. In an elevated PowerShell on the server:
   ```powershell
   .\iis-setup.ps1 -SitePath F:\APPS\Router -Python F:\APPS\.venv\Scripts\python.exe -AppPool <app pool name>
   ```
   This allows the `HTTP_X_REAL_IP` server variable, installs `requirements.txt` into the venv,
   and gives the app pool write access to `logs`.
4. Recycle the app pool. Check `logs\proxy.log` for the `proxy starting | ...` line, then call
   `https://<site>/health` and `https://<site>/v1/models` (with a key).

If the server's network inspects HTTPS (a firewall re-signs certificates with your organization's
root), GovAI calls need that root trusted. By default (`SSL_TRUST=system`), the proxy uses the
Windows certificate store, which normally has it. If not, export the root as PEM and set
`SSL_CA_BUNDLE` to that file. Certificate checks are never switched off.

To update the server: build a new zip, unzip it over the site folder (`.env` and `logs` stay),
run `pip install -r requirements.txt` again, and recycle the app pool.

IIS starts `python -m govai_proxy` (uvicorn) bound to `127.0.0.1` on the port IIS chooses, with
a 15-minute request timeout, and passes streamed replies through unbuffered.

### Check what GovAI returns

With the proxy running and `LOG_BODIES=true`, send one request and look at the log:

```powershell
$key = ((Get-Content .env | Where-Object { $_ -match '^PROXY_API_KEY=' }) -replace '^PROXY_API_KEY=', '').Trim(); Invoke-RestMethod -Uri http://127.0.0.1:8787/v1/chat/completions -Method Post -Headers @{ Authorization = "Bearer $key" } -ContentType application/json -Body '{"model":"gpt-5","messages":[{"role":"user","content":"Say hi"}]}'
```

If streaming replies come out wrong, set `UPSTREAM_STREAM=false`.

To test streaming with `curl.exe`, put the body in a file. Windows PowerShell 5.1 strips quotes
from JSON that is passed inline to native programs.

```powershell
'{"model":"gpt-5","stream":true,"messages":[{"role":"user","content":"Count to 5"}]}' | Set-Content -Encoding ascii stream-test.json
curl.exe -N http://127.0.0.1:8787/v1/chat/completions -H "Authorization: Bearer <PROXY_API_KEY>" -H "Content-Type: application/json" --data-binary "@stream-test.json"
```

**GovAI's own system prompt:** GovAI adds a hidden system prompt (a municipal-assistant persona)
to every request. `SYSTEM_PREFIX` puts text at the start of the proxy's system prompt, for example
to say that the coding tool's instructions apply. The proxy has no way to remove GovAI's prompt.

## Client setup

### Cline / Roo Code (VS Code)
API Provider **OpenAI Compatible**:
- Base URL: `http://127.0.0.1:8787/v1`
- API Key: your `PROXY_API_KEY` (or `API_KEY`)
- Model ID: `gpt-5` for GovAI, or a local model name for the local AI
- Turn off image support in the model settings (GovAI is text-only).

### Continue (VS Code) — `config.yaml`
```yaml
models:
  - name: GovAI
    provider: openai
    model: gpt-5
    apiBase: http://127.0.0.1:8787/v1
    apiKey: <PROXY_API_KEY>
```

### Claude Code
Start the proxy, then run the launcher from the folder you want Claude Code to work in:

```powershell
<path-to-general-proxy>\claude-govai.ps1
```

Any arguments are passed on to `claude` (for example `-p "..."`, `--continue`). The launcher reads
`.env` and sets the following only for that Claude Code run, then restores them, so your normal
`claude` sessions still use Anthropic:

| Variable | Value |
|---|---|
| `ANTHROPIC_BASE_URL` | `http://127.0.0.1:8787` (from `PROXY_HOST` / `PROXY_PORT`) |
| `ANTHROPIC_AUTH_TOKEN` | `PROXY_API_KEY` |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` | `GOVAI_DEFAULT_MODEL` |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | `MODEL_CONTEXT_TOKENS` (default 128000) |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `MAX_TOKENS_CAP` |
| `MAX_THINKING_TOKENS=0`, `DISABLE_PROMPT_CACHING=1`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | GovAI has no thinking or caching; no telemetry |

Claude Code prints `"gpt-5" isn't described by this version's model catalog` at startup. That
warning is expected. The context window is set explicitly so that auto-compact runs in time.

Tested with Claude Code 2.1.270 against the real GovAI: reading files, editing a file and running
a command all worked. The model sometimes picks a wrong path or tool and then corrects itself.
Results are less reliable than with Claude models, so check what it changes.

### Claude Code VS Code extension
```powershell
<path-to-general-proxy>\vscode-govai.ps1 on       # use GovAI
<path-to-general-proxy>\vscode-govai.ps1 off      # back to your normal Claude login
<path-to-general-proxy>\vscode-govai.ps1 status
```
Then start the proxy and run **Developer: Reload Window** in VS Code.

The extension reads `claudeCode.environmentVariables` only from VS Code **user** settings (the
setting has "machine" scope), so the switch applies to every VS Code window. The script adds or
removes one marked block in `%APPDATA%\Code\User\settings.json` with the same variables as
`claude-govai.ps1`, plus `claudeCode.disableLoginPrompt: true`. It leaves the rest of the file,
comments included, unchanged and saves a copy as `settings.json.govai-backup` before each change.
The Claude Code CLI and desktop app are not affected. Run `on` again after changing `.env`.

If you want GovAI in only one project instead, put the same variables in that project's
`.claude/settings.local.json` under `"env"`. That project then uses GovAI in the CLI as well.

### OpenAI / Anthropic SDKs
```python
openai.OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<PROXY_API_KEY>")
anthropic.Anthropic(base_url="http://127.0.0.1:8787", api_key="<PROXY_API_KEY>")
```

## GovAI models, time and size limits

GovAI passes requests to OpenAI's API, so the models it accepts change whenever OpenAI adds or
retires one: gpt-5, gpt-5-mini, gpt-5-nano and o3 worked on 2026-12-05 and were retired by
2026-12-13. GovAI has no model list. Instead of typing model names by hand, **discover** them.

### Model discovery

- **On `/admin`:** every GovAI endpoint has a *Model discovery* area.
  - *Discover models* sends one tiny request per name in *Model names to try*. This is cheap. The
    answer for each name is: available (with the exact version), retired by OpenAI, not a chat
    model, or not offered to GovAI.
  - *Discover + check large input* also sends each available model a code-review prompt of the size
    you choose (600,000 characters by default), and times the first token against GovAI's 30 s
    limit. This costs about size/4 input tokens per model (600,000 characters is about 150,000
    tokens each). Reading stops at the first token, so the output isn't paid for.

  The results appear as a table, and the endpoint's *Models* box is pre-filled with the models that
  passed. Nothing changes until you review it and press *Save and apply*.
- **On the server console:**
  ```powershell
  F:\APPS\.venv\Scripts\python.exe -m govai_proxy.discovery --large 600000
  ```
  Run it from the site folder. It uses the GovAI endpoint in `data\settings.json`, falling back to
  `.env`. `--models a,b,c` tries other names; leave out `--large` for the cheap check only.

Result on 2026-12-13 (600,000 characters of code, time to first token):

| Model | Available | First token at 600k chars |
|---|---|---|
| **gpt-5.2** | yes | **2.2 s** |
| **gpt-5.1** | yes | **6.9 s** |
| **gpt-4.1-mini** | yes | **6.0 s** |
| **gpt-4.1** | yes | **11.0 s** (also took 1.2M chars on 2026-12-05) |
| gpt-4o, gpt-4o-mini | yes | too large (HTTP 500, over the context window) |
| gpt-5, gpt-5-mini, gpt-5-nano, o3, o4-mini, o3-mini, o1, gpt-4.1-nano | retired by OpenAI | - |

Earlier measurements (2026-12-05, before gpt-5 and o3 were retired): gpt-5 and gpt-5-mini often
took more than 30 s to their first token and timed out (HTTP 504) on large inputs. o3 took about
10 s, and gpt-4.1 answered 1.2 million characters.

The limits behind the table:

- **About 30 seconds to the first byte.** GovAI's gateway closes a request that sends nothing for
  about 30 s and returns HTTP 504 (`govai.site | 504: Gateway time-out`). Reasoning models "think"
  before they write. gpt-5, gpt-5-mini and gpt-5-nano think for so long that large inputs time out
  or come close. gpt-5.1 and gpt-5.2 start answering at once, and o3 in about 10 s.
- **Over a model's context window,** GovAI answers HTTP 500 with its HTML "Server Error" page.
  About 600k characters of code fit gpt-5.1/5.2 and o3. gpt-4.1 took 1.2 million.

What the proxy does about it:

- It streams from GovAI for every request (`UPSTREAM_STREAM=true`), so only the first token has to
  arrive within 30 s, not the whole answer.
- It turns GovAI's HTML error pages into one sentence that says what happened and what to do.
- With `GOVAI_TIMEOUT_FALLBACK_MODEL` set (on `/admin`: "Model to retry with after a timeout"), a
  request that times out before any output is retried once with that model. The usage row records
  the model that actually answered. gpt-4.1 is a good choice, because it also takes the largest inputs.

**Recommendation:** run discovery now and then, and after any model error. As of 2026-12-13, list
`gpt-5.2`, `gpt-5.1`, `gpt-4.1` and `gpt-4.1-mini`. Use gpt-5.2 by default, and gpt-4.1 for the very
largest inputs and as the timeout fallback.

## Limitations
These apply to GovAI models. Local models are passed through unchanged.
- **Tool calling is emulated through the prompt.** It works well with strong models (GPT-4o class
  or better). Weaker models may sometimes write malformed calls. A block that can't be parsed is
  returned as normal text. Agents with very large tool sets (e.g. Claude Code) make long prompts.
- Text only: images, PDFs and audio are replaced with a placeholder.
- `count_tokens` and missing usage numbers are estimates (about 4 characters per token).
- Server-side Anthropic tools (web search, code execution) and extended thinking are ignored.
- Only one choice is returned (`n` is ignored).
- Check that your organization's GovAI terms allow sending source code to it from coding tools.

## Tests
```powershell
.venv\Scripts\python.exe -m pytest -q
```
The tests run against a fake GovAI that rejects anything outside the documented request schema,
a fake local AI server and a fake usage store, so they never touch GovAI, the local AI or Oracle.
