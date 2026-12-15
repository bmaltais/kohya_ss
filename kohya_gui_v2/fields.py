"""Declarative field registry.

A single `FieldSpec` per trainer-facing value replaces musubi-tuner-gui's
hand-synced `FIELD_NAMES` list + `settings_list` pair. One ordered mapping of
`name -> FieldSpec` is the sole source of truth for: which Gradio component
gets built, the order component values are wired into event handlers, and
how a value round-trips through TOML.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .layout_map import CURATED_ALLOW_CUSTOM


class Widget(Enum):
    TEXTBOX = "textbox"
    NUMBER = "number"
    CHECKBOX = "checkbox"
    DROPDOWN = "dropdown"
    RADIO = "radio"
    SLIDER = "slider"
    FILE = "file"
    FOLDER = "folder"


# Widgets that pick one of `FieldSpec.choices`.
CHOICE_WIDGETS = (Widget.DROPDOWN, Widget.RADIO)


@dataclass(frozen=True)
class VisibleWhen:
    """Value-based visibility condition for a FieldSpec.

    `deps` names the raw-value keys `predicate` reads (e.g. {"LoRA_type"}) so
    the tab builder knows which components must trigger a visibility
    recompute on `.change()`. `predicate` receives the same raw values dict
    `derive()` does (component values keyed by FieldSpec name) and returns
    whether the field should be visible, on top of (not instead of) the
    existing architecture-based `supports_arch` check.
    """

    deps: frozenset
    predicate: Callable[[dict], bool]


@dataclass(frozen=True)
class FieldSpec:
    """One trainer-facing (or GUI-only bookkeeping) value.

    `name` must equal the sd-scripts argparse `dest` (the TOML key) unless
    `gui_only=True`, in which case `name` is a v2-internal identifier that
    never reaches `--config_file` (e.g. "architecture", "training_type").

    `archs` / `training_types`: `None` means universal (all architectures /
    all training types support this field). A non-None set restricts when
    the field's widget group is visible and when it is eligible for
    inclusion in a saved/run config for a given selection.

    `keep_if_falsy`: by default, keys whose value is "", False, or None are
    dropped from the run config (mirrors the existing GUI's documented
    behavior). Set True for fields where a legitimate falsy value is
    meaningful and must survive (e.g. guidance_scale=0.0 for Chroma) --
    this replaces per-key hardcoded exceptions with a spec-level flag.

    `keep_empty`: a text field where a cleared box ("") is a real choice that
    differs from the trainer's default, so the run config writes `name = ""`
    instead of dropping the key (e.g. sample_uncond_skip_layers: "22" is the
    default, "" skips no block). None is still omitted.
    """

    name: str
    widget: Widget
    default: Any = None
    label: str | None = None
    info: str | None = None
    choices: list | None = None
    group: str = "general"
    archs: frozenset | None = None
    training_types: frozenset | None = None
    gui_only: bool = False
    keep_if_falsy: bool = False
    keep_empty: bool = False
    to_toml: Callable[[Any], Any] | None = None
    # Replaces `to_toml` for the run config only (what the trainer reads), where
    # v1 leaves out a value the saved config must keep (e.g. max_token_length
    # 75). None means `to_toml` applies to both.
    to_run_toml: Callable[[Any], Any] | None = None
    from_toml: Callable[[Any], Any] | None = None
    visible_when: VisibleWhen | None = None
    # GUI-only bookkeeping value that must exist as a component (so it takes
    # part in save/open) but never renders, e.g. the raw `training_type`.
    hidden: bool = False
    # For dropdowns whose valid choices depend on the architecture (e.g. the
    # LoRA type): maps an architecture key to the choices offered for it.
    # `choices` stays the full list (used to validate loaded values).
    choices_for_arch: Callable[[str | None], list] | None = None
    # {value: {field name: new value}}: when a person picks `value` in this
    # field, the tab sets those other fields (e.g. the Chroma-safe defaults on
    # picking "chroma"). Only a pick triggers it, not opening a config file,
    # so a loaded value is never overwritten. On the `architecture` field the
    # table is each architecture's defaults, and a pick sets only the fields
    # still at the previously picked architecture's value, so an edit survives
    # (see ready_defaults.py and tab_builder.input_set_updates).
    on_input_set: dict | None = None
    # Example text shown in an empty textbox (v1's "(Optional) eg: ...").
    placeholder: str | None = None
    # A bounded number shown as a slider with a visible range (Widget.SLIDER).
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None

    def supports_arch(self, arch_key: str | None) -> bool:
        return self.archs is None or arch_key is None or arch_key in self.archs

    def supports_visibility(self, raw_values: dict) -> bool:
        return self.visible_when is None or self.visible_when.predicate(raw_values)

    def choices_for(self, arch_key: str | None) -> list | None:
        """Choices offered for `arch_key` (the full list when not arch-scoped)."""
        if self.choices_for_arch is None or arch_key is None:
            return self.choices
        return self.choices_for_arch(arch_key)

    def choice_for_arch(self, arch_key: str | None, current: Any) -> Any:
        """`current` when the architecture offers it, else the architecture's
        default pick: the spec default if offered, otherwise the first choice."""
        choices = self.choices_for(arch_key)
        if not choices or current in choices:
            return current
        return self.default if self.default in choices else choices[0]

    def supports_training_type(self, training_type: str | None) -> bool:
        return (
            self.training_types is None
            or training_type is None
            or training_type in self.training_types
        )

    def coerce_to_toml(self, value: Any) -> Any:
        return self.to_toml(value) if self.to_toml else value

    def coerce_to_run_toml(self, value: Any) -> Any:
        return (
            self.to_run_toml(value) if self.to_run_toml else self.coerce_to_toml(value)
        )

    def coerce_from_toml(self, value: Any) -> Any:
        return self.from_toml(value) if self.from_toml else value

    def normalize_widget_value(self, value: Any) -> Any:
        """Coerce a loaded value so Gradio widgets (esp. Dropdown) accept it.

        Legacy JSON presets often store stringified numbers (\"75\") or values
        that argparse never listed as choices (dynamo_backend=\"no\"). Gradio
        4+ raises on preprocess when a Dropdown value is not in `choices`, so
        open→save would crash without this normalization.
        """
        try:
            value = self.coerce_from_toml(value)
        except (TypeError, ValueError):
            return self.default

        if self.widget in CHOICE_WIDGETS and self.choices is not None:
            return self._choice_for(value, default=self.default)
        return value

    def _choice_for(self, value: Any, default: Any) -> Any:
        """The choice `value` stands for (soft match: "75" is 75), `value`
        itself where the dropdown takes typed values, else `default`."""
        if value in self.choices:
            return value
        # Soft match so "75" lands on int 75, etc.
        for choice in self.choices:
            if choice == value:
                return choice
            if isinstance(choice, (int, float)) and not isinstance(value, bool):
                try:
                    if type(choice)(value) == choice and str(value).strip() != "":
                        return choice
                except (TypeError, ValueError):
                    pass
            if str(choice) == str(value):
                return choice
        if self.name in CURATED_ALLOW_CUSTOM and str(value).strip():
            # Typed values are allowed here (the dropdown takes them), e.g.
            # a custom optimizer class or a caption extension.
            return value
        return default

    def accepts(self, value: Any) -> bool:
        """Whether `value` is one this field's widget can show: the right type,
        a choice it offers, a number in its range."""
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if self.widget is Widget.CHECKBOX:
            return isinstance(value, bool)
        if self.widget in (Widget.NUMBER, Widget.SLIDER):
            below = self.minimum is not None and is_number and value < self.minimum
            above = self.maximum is not None and is_number and value > self.maximum
            return is_number and not below and not above
        if self.widget in CHOICE_WIDGETS and self.choices is not None:
            sentinel = object()
            return self._choice_for(value, default=sentinel) is not sentinel
        return isinstance(value, str) or is_number


class FieldRegistry:
    """Ordered collection of FieldSpecs with uniqueness enforced at construction.

    The insertion order of `specs` becomes the canonical order used for
    Gradio component construction and event-handler wiring -- there is no
    second list to keep in sync.
    """

    def __init__(self, specs: list):
        seen = set()
        for spec in specs:
            if spec.name in seen:
                raise ValueError(f"Duplicate FieldSpec name: {spec.name!r}")
            seen.add(spec.name)
        self._specs = list(specs)
        self._by_name = {s.name: s for s in specs}

    def __iter__(self):
        return iter(self._specs)

    def __len__(self):
        return len(self._specs)

    def __getitem__(self, name: str) -> FieldSpec:
        return self._by_name[name]

    def names(self) -> list:
        return [s.name for s in self._specs]

    def for_selection(
        self, arch_key: str | None = None, training_type: str | None = None
    ):
        """Yield specs visible/eligible for the given architecture + training type."""
        for spec in self._specs:
            if spec.supports_arch(arch_key) and spec.supports_training_type(
                training_type
            ):
                yield spec
