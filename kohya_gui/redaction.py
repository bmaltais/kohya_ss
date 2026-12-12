"""Keep secret values (API tokens, keys, passwords) out of logs, printed TOML and saved configs."""

import re
import shlex
import subprocess
import sys

from .extra_args import token_spans

REDACTED = "<redacted>"

# `token` alone or an access-style token (huggingface_token, api_token, ...), but not
# unrelated names such as max_token_length, keep_tokens or num_vectors_per_token.
_SECRET_KEY_RE = re.compile(
    r"^token$|(^|_)((huggingface|hf|access|auth|api)_token|api_?key|password|passwd|secret)$",
    re.IGNORECASE,
)
# An option name as the trainers declare them (`--seed`, `--flag=value`). Anything
# else after a secret flag (a password such as `--MySecret!`) is that flag's value.
_FLAG_RE = re.compile(r"^--[A-Za-z][A-Za-z0-9_-]*(=.*)?$", re.DOTALL)
# Settings that hold free-text command-line arguments: a secret typed there would
# be saved in clear (its key is not a secret name).
ARGUMENT_TEXT_KEYS = frozenset(
    {"additional_parameters", "extra_accelerate_launch_args"}
)
_TOML_ASSIGNMENT_RE = re.compile(r"^(\s*)([A-Za-z0-9_.\-\"]+)(\s*=\s*)(.*)$")


def is_secret_key(key) -> bool:
    """True when a config/TOML key name holds a secret value."""
    return bool(_SECRET_KEY_RE.search(str(key).strip().strip('"')))


def redact_value(key, value):
    """Return `value`, or a placeholder when `key` names a secret; recurse into dicts.
    In a box of command-line arguments, only the secrets are replaced."""
    if is_secret_key(key):
        return REDACTED if value else value
    if key in ARGUMENT_TEXT_KEYS and isinstance(value, str):
        return redact_command([arg for arg, _, _ in token_spans(value)])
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


def _display(arg: str) -> str:
    """One argv element as a person can paste it in a terminal."""
    if sys.platform == "win32":
        return subprocess.list2cmdline([arg])
    return shlex.quote(arg)


def redact_command(run_cmd) -> str:
    """Join an argv list into a display string, hiding the value of any secret `--flag`.

    Shell quoting does not hide a secret: `'--token=x'` (after `shlex.quote`) and
    `--token='x'` are redacted like `--token=x`, and so is the value after `--token`.
    """
    shown = []
    hide_next = False
    for arg in map(str, run_cmd):
        plain = _unquote(arg)
        # The raw element decides whether it is a value: a plain `--flag` is never
        # quoted, so a quoted `'--x'` or a `--word!` after a secret flag is its value.
        if hide_next and not _FLAG_RE.match(arg):
            shown.append(REDACTED)
            hide_next = False
        elif plain.startswith("--") and "=" in plain:
            hide_next = False
            flag, _, value = plain.partition("=")
            shown.append(
                f"{flag}={REDACTED}"
                if is_secret_key(flag[2:]) and value
                else _display(arg)
            )
        else:
            shown.append(_display(arg))
            hide_next = plain.startswith("--") and is_secret_key(plain[2:])
    return " ".join(shown)


def strip_secret_args(text: str) -> str:
    """`text` (a box of command-line arguments) without any secret `--flag` and
    its value; everything else stays as typed."""
    kept, drop_value = [], False
    for value, start, end in token_spans(text):
        if drop_value and not _FLAG_RE.match(value):
            drop_value = False
            continue
        drop_value = False
        flag, has_value, _ = value.partition("=")
        if _FLAG_RE.match(value) and is_secret_key(flag[2:]):
            drop_value = not has_value
            continue
        kept.append(text[start:end])
    return " ".join(kept)


def saved_value(key, value):
    """`value` as a saved config may hold it: a secret flag typed into an
    argument box is dropped (a secret setting is skipped by its key instead)."""
    if key in ARGUMENT_TEXT_KEYS and isinstance(value, str):
        return strip_secret_args(value)
    return value
