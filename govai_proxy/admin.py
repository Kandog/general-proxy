"""/admin: view and change the runtime settings (data/settings.json).

Access, in this order (anything that fails looks like a missing page or a login prompt):
1. ADMIN_PASSWORD must be set in .env, else /admin is a 404.
2. The client IP must be in ADMIN_ALLOWED_IPS, else 404.
3. HTTP Basic auth with ADMIN_PASSWORD (any user name); failed logins are
   limited per IP.
Saving also needs the form's token (a cross-site page cannot read it), so a
browser that is logged in cannot be made to change settings from elsewhere.

Secrets (endpoint keys, client API keys) are never sent back to the browser:
the page shows the last 4 characters, a blank field keeps the stored value.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import html
import ipaddress
import logging
import secrets as pysecrets
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qs

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response

from .login_throttle import LoginThrottle
from .runtime_config import (
    GENERAL_FIELDS,
    KINDS,
    Endpoint,
    RuntimeConfig,
    endpoint_settings,
    options_for,
    validate,
)
from .security import first_ip
from .discovery import check_available, check_large_input
from .tls import ssl_context

log = logging.getLogger("govai_proxy")
router = APIRouter()

NO_CACHE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'"}
_FORM_SECRET = pysecrets.token_bytes(32)  # per process: a restart only means reloading the page

LABELS = {
    "api_keys": "Client API keys",
    "cors_origins": "CORS origins",
    "trusted_proxies": "Trusted proxies",
    "max_content_length": "Max request size (bytes)",
    "record_non_2xx": "Record failed requests as usage rows",
    "log_prompt_preview": "Prompt preview in log (characters, 0 = none)",
    "log_bodies": "Log GovAI prompts and replies in full",
    "ssl_trust": "HTTPS trust",
    "ssl_ca_bundle": "Extra CA bundle (PEM file path)",
    "max_tokens_cap": "Max output tokens (0 = no cap)",
    "upstream_stream": "Always stream from upstream",
    "system_prefix": "System prompt prefix",
    "request_timeout": "Request timeout (s)",
    "timeout_fallback_model": "Model to retry with after a timeout",
    "key_header": "Key header",
    "key_prefix": "Key prefix",
    "connect_timeout": "Connect timeout (s)",
    "read_timeout": "Read timeout (s)",
    "discovery_candidates": "Model names to try (Discover models)",
}
HELP = {
    "cors_origins": "Comma separated, or *. Takes effect after the app pool is recycled.",
    "trusted_proxies": "Peers allowed to name the client via X-Real-IP (IIS on loopback).",
    "ssl_trust": "system = Windows certificate store (needed behind HTTPS inspection); certifi = Python's list.",
    "upstream_stream": "Recommended for GovAI: its gateway drops requests that send nothing for about 30 s.",
    "key_prefix": "Normally 'Bearer ' with the trailing space.",
    "discovery_candidates": "Comma separated. GovAI has no model list, so discovery tries these names.",
}


# ------------------------------------------------------------------ access


@lru_cache(maxsize=8)
def _networks(spec: str) -> tuple:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if item:
            try:
                out.append(ipaddress.ip_network(item, strict=False))
            except ValueError:
                log.warning("ignoring invalid ADMIN_ALLOWED_IPS entry %r", item)
    return tuple(out)


def admin_ip(request: Request, trusted_proxies: str) -> str:
    """The client's address: X-Real-IP when IIS (a trusted peer) set it, else the
    TCP peer, so the page also works when the proxy runs without IIS."""
    peer = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    if any(addr in n for n in _networks(trusted_proxies)):
        return first_ip(request.headers.get("x-real-ip", "")) or peer
    return peer


def _gate(request: Request) -> Response | str:
    """None-or-response style check; returns the client IP when allowed."""
    base = request.app.state.base_settings
    if not base.admin_password:
        return PlainTextResponse("Not found", status_code=404)
    ip = admin_ip(request, request.app.state.runtime.settings.trusted_proxies)
    try:
        allowed = any(ipaddress.ip_address(ip) in n for n in _networks(base.admin_allowed_ips))
    except ValueError:
        allowed = False
    if not allowed:
        log.warning("[%s] /admin refused: address not in ADMIN_ALLOWED_IPS", ip)
        return PlainTextResponse("Not found", status_code=404)
    challenge = {"WWW-Authenticate": 'Basic realm="proxy admin", charset="UTF-8"', **NO_CACHE}
    throttle = getattr(request.app.state, "admin_throttle", None)
    if throttle is None:
        throttle = request.app.state.admin_throttle = LoginThrottle(10)
    if not throttle.allowed(ip):
        return PlainTextResponse("Too many failed logins; try again later.", status_code=429,
                                 headers={**challenge, "Retry-After": str(throttle.retry_after(ip))})
    if _password_ok(request, base.admin_password):
        throttle.success(ip)
        return ip
    if request.headers.get("authorization"):
        throttle.failed(ip)
        log.warning("[%s] /admin: wrong password", ip)
    return PlainTextResponse("Authentication required", status_code=401, headers=challenge)


def _password_ok(request: Request, expected: str) -> bool:
    import base64

    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        password = base64.b64decode(value.strip()).decode("utf-8").partition(":")[2]
    except (ValueError, UnicodeDecodeError):
        return False
    return hmac.compare_digest(password.encode(), expected.encode())


def _form_token() -> str:
    return hmac.new(_FORM_SECRET, b"admin-form", hashlib.sha256).hexdigest()


# ------------------------------------------------------------------ helpers


def mask(secret: str) -> str:
    if not secret:
        return "(not set)"
    return "set, ending in " + secret[-4:] if len(secret) >= 8 else "set"


def fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()[:12]


def _split(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r", "").replace(",", "\n").split("\n") if p.strip()]


def _int(value: str, label: str, errors: list[str]) -> int:
    try:
        return int(value.strip())
    except (ValueError, AttributeError):
        errors.append(f"{label} must be a whole number.")
        return 0


def config_from_form(form: dict[str, list[str]], current: RuntimeConfig) -> tuple[RuntimeConfig, list[str]]:
    """Build the new config from the posted form. Blank secret fields keep the
    stored secret; nothing secret ever has to round-trip through the page."""
    errors: list[str] = []

    def get(name: str, default: str = "") -> str:
        return (form.get(name) or [default])[0]

    def flag(name: str) -> bool:
        return name in form

    general: dict[str, Any] = {}
    removed = set(form.get("g_remove_key", []))
    keys = [k for k in current.general.get("api_keys", []) if fingerprint(k) not in removed]
    new_keys = [k for k in _split(get("g_new_keys")) if k not in keys]
    if any(len(k) < 8 for k in new_keys):
        errors.append("New client API keys must be at least 8 characters.")
    keys += new_keys
    general["api_keys"] = keys
    for name, typ in GENERAL_FIELDS.items():
        if name == "api_keys":
            continue
        if typ is bool:
            general[name] = flag(f"g_{name}")
        elif typ is int:
            general[name] = _int(get(f"g_{name}"), LABELS.get(name, name), errors)
        else:
            general[name] = get(f"g_{name}").strip()

    old_by_name = {e.name: e for e in current.endpoints}
    endpoints: list[Endpoint] = []
    default_choice = get("default_endpoint")
    found = {k.split("_", 1)[0][1:] for k in form if k.startswith("e") and "_" in k}
    indices = sorted((i for i in found if i.isdigit()), key=int) + (["new"] if "new" in found else [])
    for i in indices:
        p = f"e{i}_"
        if flag(p + "delete"):
            continue
        name = get(p + "name").strip().lower()
        if i == "new" and not name:
            continue  # the empty "add endpoint" block
        kind = get(p + "kind", "openai")
        orig = old_by_name.get(get(p + "orig"))
        new_key = get(p + "api_key").strip()
        if flag(p + "clear_key"):
            api_key = ""
        elif new_key:
            api_key = new_key
        else:
            api_key = orig.api_key if orig else ""
        options: dict[str, Any] = {}
        for opt, (typ, default) in options_for(kind if kind in KINDS else "openai").items():
            field = p + "opt_" + opt
            if typ is bool:
                options[opt] = flag(field) if (field + "_present") in form else default
            elif typ is int:
                raw = get(field, str(default))
                options[opt] = _int(raw, f"Endpoint '{name}': {LABELS.get(opt, opt)}", errors)
            else:
                raw = get(field, str(default))
                options[opt] = raw if opt == "key_prefix" else raw.strip()
        endpoints.append(Endpoint(
            name=name, kind=kind, base_url=get(p + "base_url").strip(), api_key=api_key,
            models=_split(get(p + "models")), enabled=flag(p + "enabled"),
            default=(default_choice == i), options=options,
        ))
    return RuntimeConfig(general=general, endpoints=endpoints), errors


def changed_fields(old: RuntimeConfig, new: RuntimeConfig) -> list[str]:
    """Names (never values) of what changed, for the audit line in proxy.log."""
    out = [f"general.{k}" for k in GENERAL_FIELDS if old.general.get(k) != new.general.get(k)]
    old_eps = {e.name: e for e in old.endpoints}
    new_eps = {e.name: e for e in new.endpoints}
    out += [f"endpoint {n} removed" for n in old_eps.keys() - new_eps.keys()]
    out += [f"endpoint {n} added" for n in new_eps.keys() - old_eps.keys()]
    for n in old_eps.keys() & new_eps.keys():
        a, b = old_eps[n].to_json(), new_eps[n].to_json()
        out += [f"endpoint {n}.{k}" for k in b if a.get(k) != b.get(k)]
    return out


async def test_endpoint(ep: Endpoint, general_settings) -> str:
    """A cheap live check: the model list for an OpenAI-compatible server, a
    one-word chat for GovAI (which has no model list)."""
    s = endpoint_settings(general_settings, ep)
    verify = ssl_context(s.ssl_trust, s.ssl_ca_bundle)
    try:
        async with httpx.AsyncClient(verify=verify, timeout=httpx.Timeout(40.0, connect=10.0)) as c:
            if ep.kind == "openai":
                headers = {ep.option("key_header"): f"{ep.option('key_prefix')}{ep.api_key}"} if ep.api_key else {}
                r = await c.get(f"{ep.base_url.rstrip('/')}/models", headers=headers)
                if r.status_code != 200:
                    return f"HTTP {r.status_code} from {ep.base_url}/models"
                ids = [m.get("id") for m in r.json().get("data", []) if isinstance(m, dict)]
                return f"OK: {len(ids)} models ({', '.join(map(str, ids[:8]))}{', ...' if len(ids) > 8 else ''})"
            if not ep.models:
                return "No model listed to test with."
            r = await c.post(f"{ep.base_url.rstrip('/')}/chat/completions",
                             headers={"Authorization": f"Bearer {ep.api_key}"},
                             json={"model": ep.models[0], "messages": [{"role": "user", "content": "Reply with: OK"}]})
            if r.status_code != 200:
                return f"HTTP {r.status_code} from {ep.base_url}/chat/completions ({ep.models[0]})"
            return f"OK: {ep.models[0]} answered."
    except (httpx.HTTPError, ValueError) as exc:
        return f"Failed: {type(exc).__name__}: {str(exc)[:200]}"


# ------------------------------------------------------------------ routes


@router.get("/admin")
async def admin_page(request: Request):
    gate = _gate(request)
    if isinstance(gate, Response):
        return gate
    return _render(request, request.app.state.runtime.config)


@router.post("/admin")
async def admin_save(request: Request):
    gate = _gate(request)
    if isinstance(gate, Response):
        return gate
    ip = gate
    form = parse_qs((await request.body()).decode("utf-8", "replace"), keep_blank_values=True)
    if not hmac.compare_digest((form.get("token") or [""])[0], _form_token()):
        return _render(request, request.app.state.runtime.config,
                       errors=["The page had expired (the proxy restarted). Nothing was saved; reload and try again."])
    current: RuntimeConfig = request.app.state.runtime.config

    test_name = (form.get("test") or [""])[0]
    if test_name:
        ep = next((e for e in current.endpoints if e.name == test_name), None)
        result = await test_endpoint(ep, request.app.state.runtime.settings) if ep else "Unknown endpoint."
        log.info("[%s] admin: tested endpoint %s: %s", ip, test_name, result[:200])
        return _render(request, current, notice=f"Test of '{test_name}' (saved settings): {result}")

    disc_name = (form.get("discover") or form.get("discover_large") or [""])[0]
    if disc_name:
        return await _discover(request, ip, form, current, disc_name, large="discover_large" in form)

    new, errors = config_from_form(form, current)
    errors += validate(new)
    if errors:
        return _render(request, new, errors=errors + [
            "Nothing was saved. A new key you typed was not kept: type it again."], status=400)
    changes = changed_fields(current, new)
    if not changes:
        return _render(request, current, notice="No changes.")
    request.app.state.apply_config(new)
    log.warning("[%s] admin: settings saved, changed: %s", ip, ", ".join(changes))
    notice = "Saved and applied. Changed: " + ", ".join(changes)
    if "general.cors_origins" in changes:
        notice += ". CORS takes effect after the app pool is recycled."
    return _render(request, request.app.state.runtime.config, notice=notice)


async def _discover(request: Request, ip: str, form: dict[str, list[str]], current: RuntimeConfig,
                    name: str, large: bool) -> HTMLResponse:
    """Run model discovery on a saved GovAI endpoint and show the results, with
    the endpoint's Models box pre-filled (not saved) with the models that passed."""
    idx, ep = next(((str(i), e) for i, e in enumerate(current.endpoints) if e.name == name), (None, None))
    if ep is None or ep.kind != "govai":
        return _render(request, current, errors=["Discovery works on a saved GovAI endpoint."], status=400)
    s = request.app.state.runtime.settings
    candidates = [m.strip() for m in str(ep.option("discovery_candidates")).replace("\n", ",").split(",") if m.strip()]
    transport = getattr(request.app.state, "discovery_transport", None)  # tests
    avail = await check_available(ep.base_url, ep.api_key, candidates, ssl_trust=s.ssl_trust, ca_bundle=s.ssl_ca_bundle,
                                  transport=transport)
    passed = [r.model for r in avail if r.passed]
    size = 0
    big = []
    if large and passed:
        size = max(1000, min(_int((form.get(f"e{idx}_large_size") or ["600000"])[0], "Size", []) or 600000, 2_000_000))
        big = await check_large_input(ep.base_url, ep.api_key, passed, size, ssl_trust=s.ssl_trust,
                                      ca_bundle=s.ssl_ca_bundle, transport=transport)
        passed = [r.model for r in big if r.passed]
    log.info("[%s] admin: model discovery on %s%s: passed %s", ip, name,
             f" (large input {size:,} chars)" if size else "", ", ".join(passed) or "none")
    view = copy.deepcopy(current)
    for e in view.endpoints:
        if e.name == name and passed:
            e.models = passed
    note = (f"Discovery on '{name}': {len(passed)} model(s) passed"
            + (f" the {size:,}-character check" if size else " the availability check")
            + (". The Models box below now lists them - review it, then press Save and apply to use them."
               if passed else ". The Models box is unchanged."))
    return _render(request, view, notice=note, discovery={name: (avail, big, size)})


def _results_table(avail, big, size) -> str:
    by_model = {r.model: r for r in big}
    head = "<th>Model</th><th>Available</th><th>Version</th>"
    if size:
        head += f"<th>First token at {size:,} chars</th>"
    rows = []
    for r in avail:
        cells = [f"<td><code>{_e(r.model)}</code></td>",
                 f'<td class="{"good" if r.passed else "bad"}">{_e("yes" if r.passed else r.status)}'
                 f'{"" if r.passed else f" <span class=muted>({_e(r.detail)})</span>"}</td>',
                 f"<td class=muted>{_e(r.reported)}</td>"]
        if size:
            b = by_model.get(r.model)
            if b is None:
                cells.append("<td class=muted>-</td>")
            elif b.passed:
                cells.append(f'<td class="good">{b.seconds:.1f} s</td>')
            else:
                cells.append(f'<td class="bad">{_e(b.status)} <span class=muted>({_e(b.detail)})</span></td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="results"><tr>{head}</tr>{"".join(rows)}</table>'


# ------------------------------------------------------------------ page


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _field(name: str, label: str, value: Any, typ: type, help_text: str = "") -> str:
    hint = f'<div class="hint">{_e(help_text)}</div>' if help_text else ""
    if typ is bool:
        checked = " checked" if value else ""
        return (f'<div><label class="check"><input type="hidden" name="{name}_present" value="1">'
                f'<input type="checkbox" name="{name}" value="1"{checked}> {_e(label)}</label>{hint}</div>')
    if name.endswith("system_prefix"):
        return f'<div class="wide"><label>{_e(label)}<textarea name="{name}" rows="3">{_e(value)}</textarea></label>{hint}</div>'
    kind = "number" if typ is int else "text"
    return f'<div><label>{_e(label)}<input type="{kind}" name="{name}" value="{_e(value)}"></label>{hint}</div>'


def _endpoint_block(idx: str, ep: Endpoint | None, default_idx: str, discovery=None) -> str:
    new = ep is None
    ep = ep or Endpoint(name="", kind="openai", base_url="", enabled=True)
    title = "Add an endpoint" if new else f"{_e(ep.name)} <span class=kind>{_e(ep.kind)}</span>"
    kinds = "".join(f'<option value="{k}"{" selected" if k == ep.kind else ""}>'
                    f'{"GovAI (translated)" if k == "govai" else "OpenAI-compatible (passed through)"}</option>'
                    for k in KINDS)
    opts = "".join(_field(f"e{idx}_opt_{o}", LABELS.get(o, o), ep.option(o), typ, HELP.get(o, ""))
                   for o, (typ, _) in options_for(ep.kind).items())
    if new:
        opts = '<div class="hint">Options for the chosen kind appear after saving.</div>'
    key_hint = mask(ep.api_key) if not new else "(not set)"
    actions = "" if new else (
        f'<label class="check"><input type="checkbox" name="e{idx}_delete" value="1"> Delete this endpoint</label>'
        f'<button type="submit" name="test" value="{_e(ep.name)}" class="secondary">Test connection</button>')
    disc = ""
    if not new and ep.kind == "govai":
        results = _results_table(*discovery) if discovery else ""
        disc = f"""
  <div class="disc"><strong>Model discovery</strong>
    <div class="hint">GovAI has no model list. <em>Discover models</em> sends one tiny request per name below (cheap).
    <em>Also check large input</em> then sends each available model a code-review prompt of the size given and
    times the first token against GovAI's ~30 s limit. That costs about size/4 input tokens per model
    (600,000 characters is about 150,000 tokens each), and takes up to a few minutes.</div>
    <div class="actions">
      <button type="submit" name="discover" value="{_e(ep.name)}" class="secondary">Discover models</button>
      <label>Large input (characters)<input type="number" name="e{idx}_large_size" value="600000" style="width:10em"></label>
      <button type="submit" name="discover_large" value="{_e(ep.name)}" class="secondary">Discover + check large input</button>
    </div>
    {results}
  </div>"""
    return f"""
<fieldset class="ep">
  <legend>{title}</legend>
  <input type="hidden" name="e{idx}_orig" value="{_e(ep.name)}">
  <div class="grid">
    <label>Name<input name="e{idx}_name" value="{_e(ep.name)}" placeholder="e.g. lab-gpu"></label>
    <label>Kind<select name="e{idx}_kind">{kinds}</select></label>
    <label class="wide">URL<input name="e{idx}_base_url" value="{_e(ep.base_url)}"
      placeholder="https://ca.govai.com/api  or  http://127.0.0.1:8080/v1"></label>
    <label>API key <span class="muted">({_e(key_hint)})</span>
      <input type="password" name="e{idx}_api_key" value="" autocomplete="new-password" placeholder="leave blank to keep"></label>
    <label class="check"><input type="checkbox" name="e{idx}_clear_key" value="1"> Remove the stored key</label>
    <label class="wide">Models (comma or one per line; requests for these go here)
      <textarea name="e{idx}_models" rows="2">{_e(chr(10).join(ep.models))}</textarea></label>
    <label class="check"><input type="checkbox" name="e{idx}_enabled" value="1"{" checked" if ep.enabled else ""}> Enabled</label>
    <label class="check"><input type="radio" name="default_endpoint" value="{idx}"{" checked" if (not new and idx == default_idx) else ""}>
      Default: takes unlisted models and other /v1 paths (OpenAI-compatible only)</label>
  </div>
  <div class="grid">{opts}</div>{disc}
  <div class="actions">{actions}</div>
</fieldset>"""


def _render(request: Request, cfg: RuntimeConfig, errors: list[str] | None = None, notice: str = "",
            status: int = 200, discovery: dict | None = None) -> HTMLResponse:
    cfg = copy.deepcopy(cfg)
    g = cfg.general
    keys = "".join(
        f'<li><label class="check"><input type="checkbox" name="g_remove_key" value="{fingerprint(k)}"> remove</label> '
        f'<code>{_e(mask(k))}</code></li>' for k in g.get("api_keys", [])) or "<li class=muted>none</li>"
    general_fields = "".join(
        _field(f"g_{n}", LABELS.get(n, n), g.get(n), t, HELP.get(n, ""))
        for n, t in GENERAL_FIELDS.items() if n not in ("api_keys", "ssl_trust"))
    trust = g.get("ssl_trust", "system")
    trust_select = (f'<div><label>{LABELS["ssl_trust"]}<select name="g_ssl_trust">'
                    + "".join(f'<option value="{v}"{" selected" if v == trust else ""}>{v}</option>' for v in ("system", "certifi"))
                    + f'</select></label><div class="hint">{_e(HELP["ssl_trust"])}</div></div>')
    default_idx = next((str(i) for i, e in enumerate(cfg.endpoints) if e.default), "")
    eps = "".join(_endpoint_block(str(i), e, default_idx, (discovery or {}).get(e.name))
                  for i, e in enumerate(cfg.endpoints))
    eps += _endpoint_block("new", None, default_idx)
    msgs = "".join(f'<div class="err">{_e(m)}</div>' for m in errors or [])
    if notice:
        msgs += f'<div class="ok">{_e(notice)}</div>'
    base = request.app.state.base_settings
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proxy settings</title>
<style>
:root {{ color-scheme: light dark; --b: #8884; --accent: #2563eb; }}
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; max-width: 980px; padding: 24px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} h2 {{ font-size: 17px; margin: 28px 0 8px; }}
.muted, .hint {{ color: #888; font-size: 13px; }} .hint {{ margin: 2px 0 6px; }}
fieldset {{ border: 1px solid var(--b); border-radius: 8px; padding: 12px 16px; margin: 12px 0; }}
legend {{ font-weight: 600; padding: 0 6px; }} .kind {{ font-weight: 400; color: #888; font-size: 13px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 18px; align-items: start; }}
.wide {{ grid-column: 1 / -1; }}
label {{ display: block; font-size: 13px; }} label.check {{ font-size: 14px; padding-top: 4px; }}
input[type=text], input[type=number], input[type=password], input:not([type]), select, textarea {{
  display: block; width: 100%; box-sizing: border-box; font: inherit; padding: 6px 8px; margin-top: 2px;
  border: 1px solid var(--b); border-radius: 6px; background: transparent; color: inherit; }}
ul {{ padding-left: 18px; margin: 4px 0; }} code {{ font-size: 13px; }}
.actions {{ display: flex; gap: 16px; align-items: center; margin-top: 8px; }}
button {{ font: inherit; padding: 7px 16px; border-radius: 6px; border: 1px solid var(--accent); background: var(--accent); color: #fff; cursor: pointer; }}
button.secondary {{ background: transparent; color: var(--accent); }}
.err {{ background: #dc262622; border-left: 3px solid #dc2626; padding: 8px 12px; margin: 6px 0; }}
.ok {{ background: #16a34a22; border-left: 3px solid #16a34a; padding: 8px 12px; margin: 6px 0; }}
.save {{ position: sticky; bottom: 0; padding: 12px 0; background: Canvas; border-top: 1px solid var(--b); }}
.disc {{ border-top: 1px dashed var(--b); margin-top: 10px; padding-top: 8px; }}
.disc .actions label {{ display: inline-block; }}
table.results {{ border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
table.results td, table.results th {{ border-bottom: 1px solid var(--b); padding: 4px 10px 4px 0; text-align: left; vertical-align: top; }}
td.good {{ color: #16a34a; }} td.bad {{ color: #dc2626; }}
@media (max-width: 700px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<h1>Proxy settings</h1>
<div class="muted">Saved to {_e(request.app.state.config_path or "memory only (no settings file)")}; changes apply
immediately, to new requests. Admin password, allowed IPs, Oracle and logging stay in .env.</div>
{msgs}
<form method="post" action="/admin" autocomplete="off">
<input type="hidden" name="token" value="{_form_token()}">
<!-- First submit button in the form = what Enter in a field does: save, not "Test connection". -->
<button type="submit" tabindex="-1" aria-hidden="true" style="position:absolute;left:-9999px">Save</button>

<h2>Endpoints</h2>
<div class="muted">A request goes to the enabled endpoint that lists its model; any other model goes to the default endpoint.</div>
{eps}

<h2>Client access</h2>
<fieldset><legend>Client API keys</legend>
<div class="muted">Clients send one of these (Authorization: Bearer, x-api-key or X-API-KEY).</div>
<ul>{keys}</ul>
<label>Add keys (one per line, at least 8 characters)<textarea name="g_new_keys" rows="2" autocomplete="off"></textarea></label>
</fieldset>

<h2>General</h2>
<fieldset><div class="grid">{trust_select}{general_fields}</div></fieldset>

<div class="save"><button type="submit">Save and apply</button>
<span class="muted"> Signed in from an allowed address ({_e(base.admin_allowed_ips)}).</span></div>
</form></body></html>"""
    return HTMLResponse(page, status_code=status, headers=NO_CACHE)
