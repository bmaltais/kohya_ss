"""Keep secret values (API tokens, keys, passwords) out of logs, printed TOML and saved configs."""

import re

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


def redact_command(run_cmd) -> str:
    """Join an argv list into a display string, hiding the value of any secret `--flag`."""
    shown = []
    hide_next = False
    for arg in map(str, run_cmd):
        if hide_next and not arg.startswith("--"):
            shown.append(REDACTED)
            hide_next = False
        elif arg.startswith("--") and "=" in arg:
            hide_next = False
            flag, _, value = arg.partition("=")
            shown.append(
                f"{flag}={REDACTED}" if is_secret_key(flag[2:]) and value else arg
            )
        else:
            shown.append(arg)
            hide_next = arg.startswith("--") and is_secret_key(arg[2:])
    return " ".join(shown)
