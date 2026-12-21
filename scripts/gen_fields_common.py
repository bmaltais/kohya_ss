"""Shared helpers for scripts/gen_*_fields.py generators.

Handles: argparse action → widget mapping (with None-choice normalization),
layout_map group/label/info, and curated free-text→dropdown choices.
"""

from __future__ import annotations

import ast
import itertools
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Hiragana, Katakana, CJK Unified Ideographs (+ extensions / compatibility)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


# Fields whose legitimate 0 / 0.0 must reach the trainer: the run-config falsy
# filter would drop them and sd-scripts would apply its own default instead
# (max_data_loader_n_workers 0 -> 8, guidance_scale 0.0 -> 3.5,
# timestep_uniform_ratio 0 -> 0.01, max_grad_norm 0 (no clipping) -> 1.0,
# prior_loss_weight 0 (ignore the regularisation loss) -> 1.0). Emitted as
# `keep_if_falsy=True`; a cleared widget ("" or None) is still omitted.
KEEP_IF_FALSY = frozenset(
    {
        "max_data_loader_n_workers",
        "guidance_scale",
        "timestep_uniform_ratio",
        "max_grad_norm",
        "prior_loss_weight",
    }
)


# Text fields where a cleared box ("") is a real value the trainer must see,
# because its default is not empty: sample_uncond_skip_layers "22" is the
# official setting and "" skips no block. Emitted as `keep_empty=True`.
KEEP_EMPTY = frozenset({"sample_uncond_skip_layers"})


def _normalize_choice(c):
    """Replace literal None choice with empty string for Gradio safety."""
    return "" if c is None else c


def english_only_help(text: str) -> str:
    """Keep the English half of sd-scripts bilingual help strings.

    Upstream help is often ``\"english description / 日本語…\"``. Prefer the
    first segment that contains no CJK; fall back to the first segment.

    Pure-English strings (including those with ``" / "`` in prose, e.g.
    dataset_config's multi-resolution help) pass through unchanged — only
    split when CJK is present.
    """
    text = " ".join(str(text).split())
    if not text:
        return text
    # No CJK at all → never split; " / " appears in legitimate English help.
    if not _CJK_RE.search(text):
        return text
    # Bilingual separator used by sd-scripts
    for sep in (" / ", "／"):
        if sep in text:
            parts = [p.strip() for p in text.split(sep) if p.strip()]
            # An " / " inside the English half ("--logit_mean / --logit_std")
            # is not the separator: keep every leading part before the first
            # one that contains CJK.
            leading = list(itertools.takewhile(lambda p: not _CJK_RE.search(p), parts))
            if leading and sep == " / ":
                return " / ".join(leading)
            non_cjk = [p for p in parts if not _CJK_RE.search(p)]
            if non_cjk:
                return non_cjk[0]
            return parts[0]
    # No separator: pure-CJK help is unusable as a tooltip
    if not re.search(r"[A-Za-z]{3,}", text):
        return ""
    # Mixed without separator — strip CJK runs as a last resort
    stripped = _CJK_RE.sub("", text)
    stripped = re.sub(r"\s{2,}", " ", stripped).strip(" /|")
    return stripped or text


def action_to_widget_and_default(action):
    """Map an argparse.Action to (Widget enum name, default repr, to_toml repr,
    choices repr or None).

    Normalizes None entries in choice lists to "" and aligns default None → "".
    """
    if action.nargs == 0 and isinstance(action.default, bool):
        return "CHECKBOX", repr(bool(action.default)), "None", None
    if action.choices:
        coercer = "None"
        if action.type in (int,):
            coercer = "_to_int"
        elif action.type in (float,):
            coercer = "_to_float"
        choices_list = [_normalize_choice(c) for c in action.choices]
        default = action.default
        if default is None:
            default = ""
        else:
            default = _normalize_choice(default)
        if default not in choices_list:
            choices_list = [default] + choices_list
        # de-dupe preserving order
        seen = set()
        deduped = []
        for c in choices_list:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        return "DROPDOWN", repr(default), coercer, repr(deduped)
    if action.nargs not in (None, 1) or isinstance(action.default, (list, tuple)):
        # Space-separated "key=value" args (optimizer_args, lr_scheduler_args,
        # network_args): the widget holds a single string but sd-scripts
        # expects a list on --config_file. Round-trip via _to_arg_list /
        # _from_arg_list, mirroring the old GUIs' `str(x).replace('"',
        # "").split()` behavior (see e.g. kohya_gui/dreambooth_gui.py:1028-1032).
        if action.nargs == "*" and action.type is str:
            return "TEXTBOX", repr(""), "ARGLIST", None
        return (
            "TEXTBOX",
            repr(action.default if action.default is not None else ""),
            "None",
            None,
        )
    if action.type in (int,):
        return (
            "NUMBER",
            repr(action.default if action.default is not None else 0),
            "_to_int",
            None,
        )
    if action.type in (float,):
        return (
            "NUMBER",
            repr(action.default if action.default is not None else 0.0),
            "_to_float",
            None,
        )
    if getattr(action.type, "__name__", None) == "int_or_float":
        # sd-scripts' local `int_or_float` argparse type (lr_warmup_steps,
        # lr_decay_steps): accepts an int step count or a float (<1) ratio
        # of train steps. A bare Gradio TEXTBOX submits a str, so without
        # this coercer the value round-trips into the run TOML as a string
        # and crashes get_scheduler_fix's `int - str` arithmetic.
        return (
            "TEXTBOX",
            repr(action.default if action.default is not None else 0),
            "_to_int_or_float",
            None,
        )
    return (
        "TEXTBOX",
        repr(action.default if action.default is not None else ""),
        "None",
        None,
    )


def _safe_help(action) -> str | None:
    if action is None:
        return None
    help_text = getattr(action, "help", None)
    if not help_text or help_text == "===SUPPRESS===":
        return None
    cleaned = english_only_help(help_text)
    return cleaned or None


def layout_presentation(name: str, action=None):
    """Return (group, label_repr, info_repr, widget_override, choices_override, default_override).

    widget_override / choices_override / default_override are None unless the
    field is listed in CURATED_CHOICES / CURATED_DEFAULTS.
    """
    from kohya_gui_v2.layout_map import (
        CURATED_CHOICES,
        CURATED_DEFAULTS,
        layout_for,
    )

    lay = layout_for(name)
    group = lay.section
    label = lay.label
    info = lay.info or _safe_help(action)
    if info:
        info = english_only_help(info) or None
    if label is None:
        label = name.replace("_", " ").capitalize()

    widget_override = None
    choices_override = None
    if name in CURATED_CHOICES:
        widget_override = "DROPDOWN"
        choices = list(CURATED_CHOICES[name])
        # Gradio warns if value not in choices; empty string is a valid
        # "unset" sentinel for curated fields with allow_custom_value.
        if "" not in choices and name in (
            "optimizer_type",
            "lr_scheduler_type",
            "caption_extension",
        ):
            choices = [""] + choices
        choices_override = repr(choices)

    default_override = None
    if name in CURATED_DEFAULTS:
        default_override = repr(CURATED_DEFAULTS[name])

    return (
        group,
        repr(label),
        repr(info) if info else "None",
        widget_override,
        choices_override,
        default_override,
    )


# CURATED_CHOICES lists are a union over every tab. Lumina's `nextdit_shift`
# sits in `timestep_sampling`, so a tab with no Lumina script drops it: its
# scripts reject the value.
OMITTED_CHOICES = {
    ("dreambooth", "timestep_sampling"): {"nextdit_shift"},
    ("anima_lllite", "timestep_sampling"): {"nextdit_shift"},
}


def _without_omitted(training_type: str, name: str, choices_repr: str) -> str:
    omitted = OMITTED_CHOICES.get((training_type, name))
    if not omitted:
        return choices_repr
    return repr([c for c in ast.literal_eval(choices_repr) if c not in omitted])


def emit_field_spec_line(
    name: str,
    widget: str,
    default_repr: str,
    coercer: str,
    choices_repr: str | None,
    archs_repr: str,
    training_type: str,
    action=None,
) -> str:
    """One FieldSpec(...) source line for a generated fields module."""
    (
        group,
        label_repr,
        info_repr,
        widget_override,
        choices_override,
        default_override,
    ) = layout_presentation(name, action=action)
    if widget_override:
        widget = widget_override
    if choices_override is not None:
        choices_repr = _without_omitted(training_type, name, choices_override)
    if default_override is not None:
        default_repr = default_override

    coerce_kwargs = ""
    if coercer == "ARGLIST":
        coerce_kwargs = ", to_toml=_to_arg_list, from_toml=_from_arg_list"
    elif coercer != "None":
        coerce_kwargs = f", to_toml={coercer}, from_toml={coercer}"
    choices_kwargs = f", choices={choices_repr}" if choices_repr else ""
    keep_kwargs = ", keep_if_falsy=True" if name in KEEP_IF_FALSY else ""
    keep_kwargs += ", keep_empty=True" if name in KEEP_EMPTY else ""
    info_kwargs = f", info={info_repr}" if info_repr != "None" else ""
    return (
        f"    FieldSpec(name={name!r}, widget=Widget.{widget}, default={default_repr}, "
        f"label={label_repr}{info_kwargs}, "
        f"archs={archs_repr}, training_types=frozenset({{{training_type!r}}}), "
        f"group={group!r}{coerce_kwargs}{choices_kwargs}{keep_kwargs}),"
    )


def write_generated(out_dir: str | None, filename: str, lines: list[str]) -> str:
    """Write a generated fields module, formatted with Black (as it is
    committed), into `out_dir` (default `kohya_gui_v2/tabs`); returns its path.
    Regenerating reproduces the committed file byte for byte, which
    `tests/test_v2_form_review_fixes.py` checks."""
    import black

    out_dir = out_dir or os.path.join(ROOT, "kohya_gui_v2", "tabs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)
    source = black.format_str("\n".join(lines) + "\n", mode=black.Mode())
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(source)
    return out_path
