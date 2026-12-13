"""/admin: access rules, secrets never shown, saving, adding endpoints, routing changes live."""

import base64
import json
from html.parser import HTMLParser
from urllib.parse import urlencode

import pytest

AUTH = {"Authorization": "Bearer anything"}
CHAT = {"messages": [{"role": "user", "content": "hi"}]}
PASSWORD = "admin-pass-123"


def basic(password=PASSWORD):
    return {"Authorization": "Basic " + base64.b64encode(f"admin:{password}".encode()).decode()}


class FormReader(HTMLParser):
    """Collects what a browser would submit for the page's form as it stands."""

    def __init__(self):
        super().__init__()
        self.fields: list[tuple[str, str]] = []
        self._textarea = None
        self._select = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        name = a.get("name")
        if tag == "input" and name:
            kind = a.get("type", "text")
            if kind in ("checkbox", "radio"):
                if "checked" in a:
                    self.fields.append((name, a.get("value", "on")))
            elif kind != "submit":
                self.fields.append((name, a.get("value", "")))
        elif tag == "textarea" and name:
            self._textarea = [name, ""]
        elif tag == "select" and name:
            self._select = name
        elif tag == "option" and self._select and "selected" in a:
            self.fields.append((self._select, a.get("value", "")))

    def handle_data(self, data):
        if self._textarea is not None:
            self._textarea[1] += data

    def handle_endtag(self, tag):
        if tag == "textarea" and self._textarea:
            self.fields.append(tuple(self._textarea))
            self._textarea = None
        elif tag == "select":
            self._select = None


def read_form(html):
    r = FormReader()
    r.feed(html)
    return r.fields


def set_field(fields, name, value):
    out = [(k, v) for k, v in fields if k != name]
    if value is not None:
        out.append((name, value))
    return out


def post(c, fields, headers=None):
    return c.post("/admin", content=urlencode(fields),
                  headers={"Content-Type": "application/x-www-form-urlencoded", **basic(), **(headers or {})})


@pytest.fixture
def admin(make_client, settings):
    settings.admin_password = PASSWORD
    return make_client()


# ------------------------------------------------------------------ access


def test_off_without_admin_password(client):
    assert client.get("/admin", headers=basic()).status_code == 404


def test_ip_allowlist(make_client, settings):
    settings.admin_password = PASSWORD
    c = make_client()
    # Through IIS: the real client is 10.0.0.5, not in the default loopback-only list.
    assert c.get("/admin", headers={**basic(), "X-Real-IP": "10.0.0.5"}).status_code == 404
    settings.admin_allowed_ips = "10.0.0.0/24"
    c = make_client()
    assert c.get("/admin", headers={**basic(), "X-Real-IP": "10.0.0.5"}).status_code == 200
    assert c.get("/admin", headers={**basic(), "X-Real-IP": "10.0.1.5"}).status_code == 404


def test_password_and_throttle(admin):
    r = admin.get("/admin")
    assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]
    for _ in range(10):
        assert admin.get("/admin", headers=basic("wrong")).status_code == 401
    assert admin.get("/admin", headers=basic()).status_code == 429


def test_page_never_shows_secrets(admin, settings):
    page = admin.get("/admin", headers=basic()).text
    assert "govai-secret" not in page  # endpoint key
    assert "anything" not in page  # client API key ("anything" is long enough to show its tail only)
    assert "ending in" in page or "(not set)" in page
    assert page.count('type="password"') >= 3  # one per endpoint + the add block


# ------------------------------------------------------------------ saving


def test_save_requires_form_token(admin, govai):
    fields = read_form(admin.get("/admin", headers=basic()).text)
    fields = set_field(fields, "e0_models", "gpt-4o\ngpt-4o-mini\ngpt-4.1")
    r = post(admin, set_field(fields, "token", "forged"))
    assert "Nothing was saved" in r.text
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4.1", **CHAT})
    assert govai.requests == []  # gpt-4.1 still not routed to GovAI


def test_add_model_routes_live(admin, govai, local_ai):
    fields = read_form(admin.get("/admin", headers=basic()).text)
    r = post(admin, set_field(fields, "e0_models", "gpt-4o\ngpt-4o-mini\ngpt-4.1"))
    assert r.status_code == 200 and "Saved and applied" in r.text and "endpoint govai.models" in r.text
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4.1", **CHAT})
    assert govai.last["model"] == "gpt-4.1" and local_ai.requests == []


def test_add_endpoint_and_route_to_it(admin, local_ai):
    fields = read_form(admin.get("/admin", headers=basic()).text)
    for k, v in {"enew_name": "lab-gpu", "enew_kind": "openai", "enew_base_url": "http://lab-gpu:9000/v1",
                 "enew_models": "llama-70b", "enew_api_key": "lab-key-xyz"}.items():
        fields = set_field(fields, k, v)
    r = post(admin, fields)
    assert "endpoint lab-gpu added" in r.text, r.text[:2000]
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "llama-70b", **CHAT})
    assert str(local_ai.last.url) == "http://lab-gpu:9000/v1/chat/completions"
    assert local_ai.last.headers["authorization"] == "Bearer lab-key-xyz"
    # unlisted models still go to the default (local) endpoint
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "qwen3-coder", **CHAT})
    assert str(local_ai.last.url) == "http://127.0.0.1:8080/v1/chat/completions"
    # the new endpoint's models appear in /v1/models
    ids = [m["id"] for m in admin.get("/v1/models", headers=AUTH).json()["data"]]
    assert "llama-70b" in ids


def test_blank_key_keeps_new_key_replaces(admin, govai):
    page = admin.get("/admin", headers=basic()).text
    fields = read_form(page)
    post(admin, set_field(fields, "e0_models", "gpt-4o\ngpt-4o-mini\ngpt-4.1"))  # key field left blank
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT})
    assert govai.requests  # still authenticated with the stored key
    fields = set_field(read_form(admin.get("/admin", headers=basic()).text), "e0_api_key", "new-govai-key")
    post(admin, fields)
    r = admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT})
    assert r.status_code == 401  # the fake GovAI only knows the old key: the new one is in use


def test_client_keys_add_and_remove(admin):
    page = admin.get("/admin", headers=basic()).text
    fields = read_form(page)
    # remove every existing key, add a new one
    from govai_proxy.admin import fingerprint
    for k in ("anything", "x"):
        fields.append(("g_remove_key", fingerprint(k)))
    fields = set_field(fields, "g_new_keys", "brand-new-client-key")
    r = post(admin, fields)
    assert "general.api_keys" in r.text
    body = {"model": "gpt-4o", **CHAT}
    assert admin.post("/v1/chat/completions", headers=AUTH, json=body).status_code == 401
    assert admin.post("/v1/chat/completions", headers={"Authorization": "Bearer brand-new-client-key"}, json=body).status_code == 200


def test_invalid_settings_are_refused(admin, govai):
    fields = read_form(admin.get("/admin", headers=basic()).text)
    # the same model on two endpoints, and a bad URL
    fields = set_field(fields, "e1_models", "gpt-4o")
    fields = set_field(fields, "e1_base_url", "not-a-url")
    r = post(admin, fields)
    assert r.status_code == 400
    assert "listed by both" in r.text and "http://" in r.text and "Nothing was saved" in r.text
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT})
    assert govai.requests  # routing unchanged


def test_delete_endpoint(admin, local_ai):
    fields = read_form(admin.get("/admin", headers=basic()).text)
    fields = set_field(fields, "e0_delete", "1")  # delete GovAI
    post(admin, fields)
    admin.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT})
    assert local_ai.last.url.path == "/v1/chat/completions"  # now falls to the default endpoint


# ------------------------------------------------------------------ settings file


def test_settings_file_seeded_saved_and_backed_up(settings, govai, local_ai, store, tmp_path):
    from fastapi.testclient import TestClient

    from govai_proxy.app import create_app

    settings.admin_password = PASSWORD
    path = tmp_path / "data" / "settings.json"
    app = create_app(settings, transport=govai.transport(), local_transport=local_ai.transport(), store=store,
                     config_path=path)
    with TestClient(app, client=("127.0.0.1", 1)) as c:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert [e["name"] for e in data["endpoints"]] == ["govai", "local"]
        assert data["endpoints"][0]["api_key"] == "govai-secret"  # seeded from .env values
        fields = set_field(read_form(c.get("/admin", headers=basic()).text), "e0_models", "gpt-4o\ngpt-5")
        post(c, fields)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["endpoints"][0]["models"] == ["gpt-4o", "gpt-5"]
    assert (tmp_path / "data" / "settings.json.bak").is_file()

    # a restart reads the file, not .env
    app = create_app(settings, transport=govai.transport(), local_transport=local_ai.transport(), store=store,
                     config_path=path)
    with TestClient(app, client=("127.0.0.1", 1)) as c:
        c.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-5", **CHAT})
    assert govai.last["model"] == "gpt-5"


def test_short_new_client_key_refused(admin):
    fields = set_field(read_form(admin.get("/admin", headers=basic()).text), "g_new_keys", "short")
    r = post(admin, fields)
    assert r.status_code == 400 and "at least 8 characters" in r.text


def test_settings_file_not_reachable_over_http(admin):
    for path in ("/data/settings.json", "/settings.json", "/v1/../data/settings.json"):
        r = admin.get(path, headers=AUTH)
        assert "govai-secret" not in r.text


# ------------------------------------------------------------------ model discovery


def setup_catalogue(govai):
    govai.known_models = {"gpt-4o", "gpt-4o-mini", "big-ctx", "slow-thinker"}
    govai.retired_models = {"old-model"}
    govai.context_chars = {"gpt-4o": 50_000, "gpt-4o-mini": 50_000}
    govai.timeout_models = {"slow-thinker"}


def candidates(fields, idx, names):
    return set_field(fields, f"e{idx}_opt_discovery_candidates", ", ".join(names))


def test_discover_lists_available_models_without_saving(admin, govai):
    setup_catalogue(govai)
    fields = candidates(read_form(admin.get("/admin", headers=basic()).text), 0,
                        ["gpt-4o", "big-ctx", "old-model", "nope", "slow-thinker"])
    post(admin, fields)  # save the candidate list first
    fields = read_form(admin.get("/admin", headers=basic()).text)
    r = post(admin, fields + [("discover", "govai")])
    assert r.status_code == 200
    assert "3 model(s) passed the availability check" in r.text
    assert "retired by OpenAI" in r.text and "not offered to GovAI" in r.text
    # Models box pre-filled with what passed - but nothing saved yet
    pre = dict(read_form(r.text))["e0_models"]
    assert pre.split("\n") == ["gpt-4o", "big-ctx", "slow-thinker"]
    assert admin.app.state.runtime.config.endpoints[0].models == ["gpt-4o", "gpt-4o-mini"]


def test_discover_with_large_input_check(admin, govai):
    setup_catalogue(govai)
    fields = candidates(read_form(admin.get("/admin", headers=basic()).text), 0,
                        ["gpt-4o", "big-ctx", "slow-thinker", "old-model"])
    post(admin, fields)
    fields = set_field(read_form(admin.get("/admin", headers=basic()).text), "e0_large_size", "100000")
    r = post(admin, fields + [("discover_large", "govai")])
    assert "1 model(s) passed the 100,000-character check" in r.text
    assert "too large" in r.text and "timeout" in r.text
    assert dict(read_form(r.text))["e0_models"] == "big-ctx"
    # the large prompt really was large, and streamed
    big = [q for q in govai.requests if sum(len(m["content"]) for m in q["messages"]) > 90_000]
    assert {q["model"] for q in big} == {"gpt-4o", "big-ctx", "slow-thinker"} and all(q["stream"] for q in big)
    # then saving uses the pre-filled list
    r = post(admin, read_form(r.text))
    assert "endpoint govai.models" in r.text
    assert admin.app.state.runtime.config.endpoints[0].models == ["big-ctx"]


def test_discover_needs_form_token(admin, govai):
    fields = set_field(read_form(admin.get("/admin", headers=basic()).text), "token", "forged")
    r = post(admin, fields + [("discover", "govai")])
    assert "Nothing was saved" in r.text and govai.requests == []


def test_discovery_command_line(settings, govai, tmp_path, capsys, monkeypatch):
    """python -m govai_proxy.discovery, against the fake GovAI."""
    import govai_proxy.discovery as d

    setup_catalogue(govai)
    real = d._client
    monkeypatch.setattr(d, "_client", lambda base, trust, ca, rt, transport=None: real(base, trust, ca, rt, govai.transport()))
    monkeypatch.setattr("govai_proxy.config.load_settings", lambda *a, **k: settings)
    settings.data_dir = str(tmp_path)
    assert d.main(["--models", "gpt-4o,big-ctx,old-model", "--large", "100000"]) == 0
    out = capsys.readouterr().out
    assert "Available: gpt-4o, big-ctx" in out
    assert "First token within the limit at 100,000 characters: big-ctx" in out
