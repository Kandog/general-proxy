"""Turn the GovAI proxy on or off for the Claude Code VS Code extension.

The extension only reads `claudeCode.environmentVariables` from VS Code *user*
settings (the setting has "machine" scope, so workspace settings are ignored).
This script adds or removes one marked block in the user settings.json and
leaves the rest of the file, comments included, exactly as it was.

    python -m govai_proxy.vscode_setup on|off|status [--settings PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

from .config import Settings, load_settings

BEGIN = "// >>> GovAI proxy for Claude Code (managed by vscode-govai.ps1; remove with: vscode-govai.ps1 off)"
END = "// <<< GovAI proxy for Claude Code"
MANAGED_KEYS = ("claudeCode.environmentVariables", "claudeCode.disableLoginPrompt")
BLOCK_RE = re.compile(r"[ \t]*" + re.escape(BEGIN) + r".*?" + re.escape(END) + r"[ \t]*\r?\n?", re.S)


def default_settings_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Code" / "User" / "settings.json"
    return Path.home() / ".config" / "Code" / "User" / "settings.json"


def claude_env(s: Settings, context_tokens: int) -> dict[str, str]:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "") else s.host
    model = s.default_model
    return {
        "ANTHROPIC_BASE_URL": f"http://{host}:{s.port}",
        "ANTHROPIC_AUTH_TOKEN": s.proxy_api_key or "govai-proxy",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(s.max_tokens_cap or 16384),
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context_tokens),
        "MAX_THINKING_TOKENS": "0",
        "DISABLE_PROMPT_CACHING": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def render_block(env: dict[str, str], indent: str = "  ") -> str:
    items = ",\n".join(
        f"{indent}{indent}{{ \"name\": {json.dumps(k)}, \"value\": {json.dumps(v)} }}" for k, v in env.items()
    )
    return (
        f"{indent}{BEGIN}\n"
        f"{indent}\"claudeCode.environmentVariables\": [\n{items}\n{indent}],\n"
        f"{indent}\"claudeCode.disableLoginPrompt\": true,\n"
        f"{indent}{END}\n"
    )


def _strip_block(text: str) -> str:
    return BLOCK_RE.sub("", text)


def _unmanaged_conflicts(text: str) -> list[str]:
    rest = _strip_block(text)
    # Ignore commented-out lines when looking for the keys.
    live = "\n".join(line for line in rest.splitlines() if not line.lstrip().startswith("//"))
    return [k for k in MANAGED_KEYS if f'"{k}"' in live]


def turn_on(path: Path, env: dict[str, str]) -> str:
    text = path.read_text(encoding="utf-8") if path.exists() else "{\n}\n"
    conflicts = _unmanaged_conflicts(text)
    if conflicts:
        raise SystemExit(
            f"{path} already sets {', '.join(conflicts)} outside the GovAI block. "
            "Remove those lines (or merge them by hand) and run this again."
        )
    text = _strip_block(text)
    brace = text.find("{")
    if brace == -1:
        raise SystemExit(f"{path} does not look like a settings file (no opening brace).")
    newline = text.find("\n", brace)
    insert_at = newline + 1 if newline != -1 else brace + 1
    prefix = text[:insert_at] if newline != -1 else text[:insert_at] + "\n"
    return prefix + render_block(env) + text[insert_at:]


def turn_off(path: Path) -> str:
    return _strip_block(path.read_text(encoding="utf-8"))


def write(path: Path, new_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # Keep the first backup: it is the file as it was before this script
        # ever touched it (later runs would only back up our own block).
        backup = path.with_name(path.name + ".govai-backup")
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f"Backup: {backup}")
    path.write_text(new_text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["on", "off", "status"])
    parser.add_argument("--settings", type=Path, default=default_settings_path(), help="VS Code user settings.json")
    parser.add_argument("--env-file", default=str(Path(__file__).resolve().parent.parent / ".env"))
    args = parser.parse_args(argv)

    path: Path = args.settings
    enabled = path.exists() and BEGIN in path.read_text(encoding="utf-8")

    if args.action == "status":
        print(f"GovAI proxy for the Claude Code extension is {'ON' if enabled else 'OFF'} ({path})")
        return 0
    if args.action == "off":
        if not enabled:
            print("Already off.")
            return 0
        write(path, turn_off(path))
        print("Turned OFF. Reload VS Code (Developer: Reload Window) to go back to your normal Claude login.")
        return 0

    s = load_settings(args.env_file)
    context_tokens = int(os.environ.get("MODEL_CONTEXT_TOKENS") or 128000)
    write(path, turn_on(path, claude_env(s, context_tokens)))
    host = "127.0.0.1" if s.host in ("0.0.0.0", "") else s.host
    print(f"Turned ON: the Claude Code extension will use the GovAI proxy at http://{host}:{s.port} (model {s.default_model}).")
    print("Start the proxy (run.ps1), then reload VS Code (Developer: Reload Window).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
