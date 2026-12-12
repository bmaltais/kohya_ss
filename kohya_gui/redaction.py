"""Keep secret values (API tokens, keys, passwords) out of logs, printed TOML and saved configs."""

import re
import shlex

REDACTED = "<redacted>"

# `token` alone or an access-style token (huggingface_token, api_token, ...), but not
# unrelated names such as max_token_length, keep_tokens or num_vectors_per_token.
_SECRET_KEY_RE = re.compile(
    r"^token$|(^|_)((huggingface|hf|access|auth|api)_token|api_?key|password|passwd|secret)$",
    re.IGNORECASE,
)
_TOML_ASSIGNMENT_RE = re.compile(r"^(\s*)([A-Za-z0-9_.\-\"]+)(\s*=\s*)(.*)$")


def is_secret_key(key) -> bool:
    """True when a config/TOML key name holds a secret value."""
    return bool(_SECRET_KEY_RE.search(str(key).strip().strip('"')))


def redact_value(key, value):
    """Return `value`, or a placeholder when `key` names a secret; recurse into dicts."""
    if is_secret_key(key):
        return REDACTED if value else value
    if isinstance(value, dict):
        return {k: redact_value(k, v) for k, v in value.items()}
    return value


def redact_toml_text(text: str) -> str:
    """Replace the value of every `secret_key = value` line in TOML text."""

    def _redact_line(line: str) -> str:
        match = _TOML_ASSIGNMENT_RE.match(line)
        if match and is_secret_key(match.group(2)):
            indent, key, equals, value = match.groups()
            if value.strip() not in ("", '""', "''"):
                return f'{indent}{key}{equals}"{REDACTED}"'
        return line

    return "\n".join(_redact_line(line) for line in text.splitlines())


def _unquote(arg: str) -> str:
    """Strip the shell quoting layers (`shlex.quote`, user quotes) from one argv element."""
    for _ in range(4):
        if not arg or arg[0] not in "'\"":
            break
        try:
            parts = shlex.split(arg)
        except ValueError:
            break
        if len(parts) != 1 or parts[0] == arg:
            break
        arg = parts[0]
    return arg


def redact_command(run_cmd) -> str:
    """Join an argv list into a display string, hiding the value of any secret `--flag`.

    Shell quoting does not hide a secret: `'--token=x'` (after `shlex.quote`) and
    `--token='x'` are redacted like `--token=x`, and so is the value after `--token`.
    """
    shown = []
    hide_next = False
    for arg in map(str, run_cmd):
        plain = _unquote(arg)
        # The raw element decides whether it is a value: shlex.quote never quotes a
        # plain `--flag`, so a quoted `'--x'` after a secret flag is its value.
        if hide_next and not arg.startswith("--"):
            shown.append(REDACTED)
            hide_next = False
        elif plain.startswith("--") and "=" in plain:
            hide_next = False
            flag, _, value = plain.partition("=")
            shown.append(
                f"{flag}={REDACTED}" if is_secret_key(flag[2:]) and value else arg
            )
        else:
            shown.append(arg)
            hide_next = plain.startswith("--") and is_secret_key(plain[2:])
    return " ".join(shown)
