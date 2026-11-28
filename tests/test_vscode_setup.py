import json
import re

import pytest

from govai_proxy.config import Settings
from govai_proxy.vscode_setup import BEGIN, claude_env, main, turn_off, turn_on

ORIGINAL = """{
    "editor.fontSize": 14,
    "claudeCode.preferredLocation": "panel",
\t// VS Code security
  //"security.workspace.trust.enabled": true,
// LLM providers (local only)
  "cline.llm.apiBaseUrl": "http://localhost:1234",
}
"""


def jsonc_load(text: str):
    """Parse like VS Code: allow // comments and trailing commas."""
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))
    return json.loads(re.sub(r",(\s*[}\]])", r"\1", text))


@pytest.fixture
def env():
    return claude_env(Settings(api_keys=["local-key"], port=8787, default_model="gpt-4o"), 128000)


def test_on_adds_block_and_keeps_everything_else(tmp_path, env):
    path = tmp_path / "settings.json"
    path.write_text(ORIGINAL, encoding="utf-8")
    new = turn_on(path, env)
    data = jsonc_load(new)
    assert data["claudeCode.disableLoginPrompt"] is True
    got = {item["name"]: item["value"] for item in data["claudeCode.environmentVariables"]}
    assert got["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert got["ANTHROPIC_AUTH_TOKEN"] == "local-key"
    assert got["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "128000"
    assert data["claudeCode.preferredLocation"] == "panel"
    for line in ORIGINAL.splitlines():
        assert line in new  # comments and formatting untouched


def test_on_twice_then_off_restores_original(tmp_path, env):
    path = tmp_path / "settings.json"
    path.write_text(ORIGINAL, encoding="utf-8")
    path.write_text(turn_on(path, env), encoding="utf-8")
    path.write_text(turn_on(path, env), encoding="utf-8")
    assert path.read_text(encoding="utf-8").count(BEGIN) == 1
    assert turn_off(path) == ORIGINAL


def test_refuses_when_keys_already_set_by_hand(tmp_path, env):
    path = tmp_path / "settings.json"
    path.write_text('{\n  "claudeCode.environmentVariables": []\n}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        turn_on(path, env)


def test_commented_out_key_is_not_a_conflict(tmp_path, env):
    path = tmp_path / "settings.json"
    path.write_text('{\n  // "claudeCode.disableLoginPrompt": false,\n}\n', encoding="utf-8")
    jsonc_load(turn_on(path, env))


def test_empty_object_and_missing_file(tmp_path, env):
    path = tmp_path / "settings.json"
    path.write_text("{}", encoding="utf-8")
    assert jsonc_load(turn_on(path, env))["claudeCode.disableLoginPrompt"] is True
    assert jsonc_load(turn_on(tmp_path / "missing.json", env))["claudeCode.disableLoginPrompt"] is True


def test_cli_on_off_with_backup(tmp_path, capsys):
    path = tmp_path / "settings.json"
    path.write_text(ORIGINAL, encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("PROXY_API_KEY=k\nGOVAI_MODELS=gpt-4o\n", encoding="utf-8")
    assert main(["on", "--settings", str(path), "--env-file", str(env_file)]) == 0
    assert (tmp_path / "settings.json.govai-backup").read_text(encoding="utf-8") == ORIGINAL
    assert main(["status", "--settings", str(path)]) == 0
    assert "ON" in capsys.readouterr().out
    assert main(["off", "--settings", str(path)]) == 0
    assert path.read_text(encoding="utf-8") == ORIGINAL
