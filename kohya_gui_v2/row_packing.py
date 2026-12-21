"""Pack a section's fields into rows by width.

Each field takes a share of a row (`row_weight`) and a row holds
`ROW_CAPACITY` shares: four numbers, checkboxes or short dropdowns, two paths,
a path and two small fields, or one long text. So a path input is never
squeezed (at most two paths a row) and a small field no longer gets a card to
itself.

v1's row keys (`layout_map`) still hold fields together: specs that share a key
stay in one row until it is full, and a row never joins two different keys.
Fields with no key fill the rows by their width.
"""

from __future__ import annotations

from typing import Optional

from .fields import FieldSpec, Widget
from .layout_map import layout_for, path_kind_for

ROW_CAPACITY = 4

# Shares of a row by kind of field.
_SMALL, _HALF, _FULL = 1, 2, ROW_CAPACITY

# Free text that needs the whole row (argument lists, prompts, comments).
_LONG_TEXT = frozenset(
    {
        "additional_parameters",
        "base_weights",
        "block_alphas",
        "block_dims",
        "caption_prefix",
        "caption_suffix",
        "conv_block_alphas",
        "conv_block_dims",
        "down_lr_weight",
        "extra_accelerate_launch_args",
        "extra_network_args",
        "in_dims",
        "lr_scheduler_args",
        "metadata_description",
        "metadata_tags",
        "mid_lr_weight",
        "network_args",
        "optimizer_args",
        "sample_prompts",
        "system_prompt",
        "training_comment",
        "up_lr_weight",
    }
)
# Short free text: a name, a size, a separator, a device.
_SHORT_TEXT = frozenset(
    {
        "caption_separator",
        "compile_backend",
        "gpu_ids",
        "init_word",
        "keep_tokens_separator",
        "lr_decay_steps",
        "lr_warmup_steps",
        "multiline_caption_separator",
        "output_name",
        "resolution",
        "secondary_separator",
        "show_timesteps_resolution",
        "t5xxl_device",
        "t5xxl_dtype",
        "token_string",
    }
)


def row_weight(spec: FieldSpec) -> int:
    """The share of a row `spec` takes (`ROW_CAPACITY` is a whole row)."""
    if path_kind_for(spec.name):
        return _HALF
    if spec.widget is Widget.TEXTBOX:
        if spec.name in _LONG_TEXT:
            return _FULL
        return _SMALL if spec.name in _SHORT_TEXT else _HALF
    if spec.widget in (Widget.RADIO, Widget.SLIDER):
        return _HALF
    return _SMALL


def pack_rows(
    specs: list[FieldSpec], ignore_row_keys: bool = False
) -> list[list[FieldSpec]]:
    """`specs`, in order, as rows. Callers pass specs already ordered by
    `sort_specs_for_rows` (or, with `ignore_row_keys`, in the order to show)."""
    keys = [None if ignore_row_keys else layout_for(s.name).row for s in specs]
    # A key held by one field only keeps nothing together: it is no key.
    keys = [k if keys.count(k) > 1 else None for k in keys]
    rows: list[list[FieldSpec]] = []
    current: list[FieldSpec] = []
    used = 0
    row_key: Optional[str] = None
    for spec, key in zip(specs, keys):
        weight = row_weight(spec)
        joins = (
            current
            and used + weight <= ROW_CAPACITY
            and (key is None or row_key is None or key == row_key)
        )
        if not joins:
            if current:
                rows.append(current)
            current, used, row_key = [], 0, None
        current.append(spec)
        used += weight
        row_key = row_key or key
    if current:
        rows.append(current)
    return rows


def sort_specs_for_rows(specs: list[FieldSpec]) -> list[FieldSpec]:
    """Stable-sort so specs that share a layout row key become adjacent.

    FieldSpecs are stored alphabetically in the registry, but legacy row
    membership groups fields that may sit far apart alphabetically. Event
    wiring is rebuilt from ``registry.names()`` regardless of creation order,
    so reordering for layout is safe.
    """
    first_row_index: dict[str, int] = {}
    for i, spec in enumerate(specs):
        key = layout_for(spec.name).row
        if key is not None and key not in first_row_index:
            first_row_index[key] = i

    def sort_key(pair: tuple[int, FieldSpec]) -> tuple[int, int]:
        i, spec = pair
        key = layout_for(spec.name).row
        group = first_row_index[key] if key is not None else i
        return (group, i)

    return [spec for _, spec in sorted(enumerate(specs), key=sort_key)]
