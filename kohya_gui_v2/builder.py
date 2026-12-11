"""Gradio widget builder driven entirely by a FieldRegistry.

`build_components` is the single place that turns FieldSpecs into Gradio
components. The returned ordered dict IS the order used for save/open/train
event wiring elsewhere -- there is no second hand-maintained list (the
musubi-tuner-gui FIELD_NAMES/settings_list drift this design eliminates).
"""

from collections import OrderedDict
from typing import Optional

import gradio as gr

from .fields import CHOICE_WIDGETS, FieldRegistry, Widget

try:
    from .layout_map import CURATED_ALLOW_CUSTOM
except ImportError:  # pragma: no cover - layout_map always present in package
    CURATED_ALLOW_CUSTOM = frozenset()

_WIDGET_FACTORIES = {
    Widget.TEXTBOX: gr.Textbox,
    Widget.NUMBER: gr.Number,
    Widget.CHECKBOX: gr.Checkbox,
    Widget.DROPDOWN: gr.Dropdown,
    Widget.RADIO: gr.Radio,
    Widget.SLIDER: gr.Slider,
    Widget.FILE: gr.Textbox,  # path textbox + browse button is wired by callers, same as existing GUI
    Widget.FOLDER: gr.Textbox,
}


class ArchDropdown(gr.Dropdown):
    """A dropdown whose choices change with the architecture.

    The browser can send an event the value it held just before a response
    changed the choices (and the reverse), so the server must not reject a
    value that is outside its current choices: that surfaced as an error toast
    while opening a config for another architecture. The browser still offers
    only the architecture's choices.
    """

    def get_block_name(self) -> str:
        return "dropdown"  # reuse Dropdown's frontend component

    def preprocess(self, payload):
        return payload


def initial_value(spec, config=None):
    """The value a spec's component starts with: the persisted GUI default
    when `config` has one, else the spec default."""
    return spec.default if config is None else config.get(spec.name, spec.default)


def build_components(
    registry: FieldRegistry,
    config=None,
    *,
    elem_id_prefix: Optional[str] = None,
    elem_classes: Optional[list] = None,
    visible: bool = True,
    arch_key: Optional[str] = None,
) -> "OrderedDict[str, object]":
    """Instantiate one Gradio component per non-gui_only, visible-by-default
    FieldSpec, in registry order. `config` is a GUIConfig-like object
    exposing `.get(name, default)` for persisted GUI defaults
    (kohya_gui.class_gui_config.KohyaSSGUIConfig / musubi's GUIConfig share
    this interface).

    Optional `elem_id_prefix` (e.g. ``\"v2_lora\"``) yields
    ``elem_id=\"{prefix}_{name}\"``; `elem_classes` are applied to every widget.
    `visible` is the initial visibility of every widget built; `arch_key` picks
    the choices of dropdowns whose choices depend on the architecture.
    """
    components: "OrderedDict[str, object]" = OrderedDict()
    for spec in registry:
        factory = _WIDGET_FACTORIES[spec.widget]
        if spec.choices_for_arch is not None:
            factory = ArchDropdown
        default = initial_value(spec, config)
        if spec.choices_for_arch is not None:
            default = spec.choice_for_arch(arch_key, default)

        kwargs = {
            "value": default,
            "label": spec.label or spec.name,
            "visible": visible,
        }
        if spec.info:
            kwargs["info"] = spec.info
        if spec.widget in CHOICE_WIDGETS and spec.choices is not None:
            choices = spec.choices_for(arch_key)
            if spec.widget is Widget.RADIO:
                # A radio needs a label for every option; blank means "not set".
                choices = [("default", c) if c == "" else c for c in choices]
            kwargs["choices"] = choices
            if spec.name in CURATED_ALLOW_CUSTOM:
                kwargs["allow_custom_value"] = True
        if spec.widget is Widget.SLIDER:
            kwargs["minimum"] = 0 if spec.minimum is None else spec.minimum
            kwargs["maximum"] = 1 if spec.maximum is None else spec.maximum
            if spec.step:
                kwargs["step"] = spec.step
        if spec.placeholder and spec.widget is Widget.TEXTBOX:
            kwargs["placeholder"] = spec.placeholder
        if elem_id_prefix:
            kwargs["elem_id"] = f"{elem_id_prefix}_{spec.name}"
        if elem_classes:
            kwargs["elem_classes"] = list(elem_classes)

        components[spec.name] = factory(**kwargs)

    return components
