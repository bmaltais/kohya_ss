"""Pure visibility rules for a v2 training tab.

One place decides which fields, sections and row groups show for an
architecture and the current values. The tab builder uses it twice: to build
every component with the right initial `visible` (so the first page load is
already correct), and to answer each later change. It never touches Gradio.
"""

from __future__ import annotations

from typing import Iterable, Optional

from .fields import FieldSpec
from .layout_map import layout_for


def section_of(spec: FieldSpec) -> str:
    return spec.group or layout_for(spec.name).section


def resolve_values(
    specs: Iterable[FieldSpec], arch_key: Optional[str], raw_values: dict
) -> dict:
    """`raw_values` with every architecture-scoped dropdown set to a choice its
    architecture offers (e.g. a LoRA type left over from another architecture)."""
    out = dict(raw_values)
    for spec in specs:
        if spec.choices_for_arch is not None and spec.name in out:
            out[spec.name] = spec.choice_for_arch(arch_key, out[spec.name])
    return out


def field_visibility(
    specs: Iterable[FieldSpec], arch_key: Optional[str], raw_values: dict
) -> dict:
    """name -> visible, from the architecture, `hidden` and `visible_when`.

    A `visible_when` predicate also sees the architecture, as `architecture`."""
    raw_values = {**raw_values, "architecture": arch_key}
    return {
        spec.name: (
            not spec.hidden
            and spec.supports_arch(arch_key)
            and spec.supports_visibility(raw_values)
        )
        for spec in specs
    }


def section_visibility(specs: Iterable[FieldSpec], field_visible: dict) -> dict:
    """section -> visible: a section shows only while one of its fields does."""
    out: dict = {}
    for spec in specs:
        out[section_of(spec)] = (
            out.get(section_of(spec), False) or field_visible[spec.name]
        )
    return out


def group_visibility(groups: Iterable[Iterable[str]], field_visible: dict) -> list:
    """For each row group (a list of field names): visible while any field is."""
    return [any(field_visible[name] for name in names) for names in groups]
