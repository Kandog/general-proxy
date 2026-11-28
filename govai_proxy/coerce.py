"""The three ways this app turns an untrusted value into an int, in one place.

There were three near-identical private helpers with similar names - _int_env in
config.py, _int_or_none in usage.py, int_arg in the old dashboard. They behave
differently ON PURPOSE - a bad setting should be loud, a bad token count should
be "unknown", and a bad query-string page number should be a documented default -
and that is exactly why they belong side by side rather than in three files,
where importing the wrong one fails quietly: a bad setting becomes a silent
default, or a mistyped ?page= becomes a traceback.

Pick by what a bad value should DO:

  int_env(name, default)         a setting from the environment. Unset/empty is
                                 the default; a non-numeric value is an error,
                                 raised at import time.
  bool_env(name, default)        same, for on/off settings.
  int_or_none(value, minimum)    a value that may legitimately be absent or
                                 junk: report nothing, let the caller decide.
  int_or_default(value, default) a value from a URL or another app's JSON: an
                                 unparseable value is the documented default.

Nothing here is Oracle-, Flask- or proxy-specific, so any module can import this
one without creating a cycle.
"""

import os


def parse_int(value):
    """int(value), or a ValueError that names what was wrong."""
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"expected an integer, got {value!r}") from None


def int_env(name, default):
    """Read an integer environment variable.

    Unset or empty gives `default`; anything else must parse. The two cases are
    separated deliberately:

    - os.getenv's own default= only covers "unset", and an *empty* value is easy
      to produce by accident in an IIS environmentVariable entry (web.config), so
      empty is treated as "not set" here too.
    - a value that is present and is NOT a number was typed on purpose, so
      guessing the default would hide a misconfiguration until some unrelated
      behaviour looked odd. Raising while config.py is still being imported puts
      the variable name in the message at the earliest possible moment.
    """
    raw = _env_raw(name)
    if raw is None:
        return default
    try:
        return parse_int(raw)
    except ValueError:
        raise ValueError(
            f"environment variable {name} must be an integer or unset/empty, "
            f"got {raw!r}"
        ) from None


def bool_env(name, default):
    """Read an on/off environment variable.

    Accepts the spellings people actually type into a .env file, case-
    insensitively. An unrecognised non-empty value raises for the same reason
    int_env does: a switch that silently means its opposite is worse than a
    startup failure that names the switch.
    """
    raw = _env_raw(name)
    if raw is None:
        return default
    text = raw.strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"environment variable {name} must be one of true/false, 1/0, yes/no, "
        f"on/off or unset/empty, got {raw!r}")


def int_or_none(value, minimum=None):
    """int(value), or None when it is not an integer (or is below `minimum`).

    For values that may legitimately be missing or nonsense - a token count an
    upstream chose not to report, a status that was never set. Never raises,
    never guesses; the caller decides what None means.

    `minimum` covers "a number outside this range is not information, it is the
    absence of information": usage.py passes minimum=0 for token counts, so a
    negative count from an unknown upstream cannot be SUMmed into a report's
    totals as a subtraction.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if minimum is not None and number < minimum:
        return None
    return number


def int_or_default(value, default, minimum=None):
    """int(value), or `default` when it is not an integer (or is below `minimum`).

    For input that comes from a human-typed URL (?page=abc) or another app's
    JSON: the right answer is documented behaviour, not a 500 page. Callers that
    also need an upper bound clamp it themselves.
    """
    number = int_or_none(value, minimum=minimum)
    return default if number is None else number


def _env_raw(name):
    """The value of `name` as real text, or None for "treat as unset".

    Shared by int_env/bool_env so their idea of "not set" (absent, or present
    but empty/whitespace only) cannot drift apart.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return raw
