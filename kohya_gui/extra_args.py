"""Split a free-text argument box (Additional parameters, Extra accelerate
launch arguments) into the arguments of a command."""


class ExtraArgsError(ValueError):
    """The text cannot be split into arguments."""


def _tokens(text: str):
    """(tokens, quote left open). A token is (value, start, end) in `text`.

    Whitespace separates tokens. A quote (" or ') groups what follows up to the
    same quote, so `--x "a b"` is two tokens and the quotes are not part of the
    value. Nothing else is special: a backslash stays as typed (Windows paths).
    """
    tokens, value, start, quote = [], [], None, None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
            else:
                value.append(ch)
        elif ch in "\"'":
            quote = ch
            if start is None:
                start = i
        elif ch.isspace():
            if start is not None:
                tokens.append(("".join(value), start, i))
                value, start = [], None
        else:
            value.append(ch)
            if start is None:
                start = i
    if start is not None:
        tokens.append(("".join(value), start, len(text)))
    return tokens, quote


def split_extra_args(text: str) -> list[str]:
    """The arguments `text` stands for. Raises ExtraArgsError on an unclosed quote."""
    tokens, quote = _tokens(text or "")
    if quote:
        raise ExtraArgsError(f"a {quote} quote is never closed")
    return [value for value, _, _ in tokens]


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """(value, start, end) of each argument; an unclosed quote runs to the end."""
    return _tokens(text or "")[0]


def extra_args_problem(boxes: dict) -> str | None:
    """A message for the first box (`{"Label": text}`) with an unclosed quote,
    None when every box splits."""
    for label, text in boxes.items():
        try:
            split_extra_args(text)
        except ExtraArgsError as exc:
            return f"{label}: {exc}. Close the quote or remove it."
    return None
