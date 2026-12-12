"""Shared training-tab builder for all v2 training types.

Consolidates the six near-identical ``*_tab.py`` modules: accordion sections,
multi-field rows, per-component arch visibility, save/open/train wiring, and
the live client-side parameter filter.

CRITICAL CONTRACT: components may be *created* in section order, but every
event's input/output list is rebuilt from ``registry.names()`` order so
save/open/train never misalign values.
"""

from __future__ import annotations

import contextlib
import html
import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime

import gradio as gr
import toml

from kohya_gui.class_command_executor import CommandExecutor
from kohya_gui.class_sample_images import create_prompt_file
from kohya_gui.common_gui import (
    get_any_file_path,
    get_file_path,
    get_folder_path,
    get_saveasfile_path,
    print_command_and_toml,
    require_writable_directory,
    setup_environment,
    validate_folder_path,
    verify_image_folder_pattern,
)
from kohya_gui.extra_args import extra_args_problem, split_extra_args
from kohya_gui.redaction import is_secret_key, redact_command

from .aids import (
    DATASET_PREPARATION_TYPES,
    NO_PRESET,
    PRESET_FOLDERS,
    TENSORBOARD_TYPES,
    build_dataset_preparation,
    build_tensorboard,
    preset_choices,
    preset_path,
)
from .arch_suggestion import suggestion_notice
from .builder import build_components, initial_value
from .config_defaults import config_defaults
from .config_io import build_run_config, load_config, save_config
from .controls import BIG_RANK_FIELDS, slider_maximum
from .essentials import ESSENTIALS, ESSENTIALS_SECTION
from .fields import FieldRegistry, FieldSpec, Widget
from .layout_map import (
    OPEN_BY_DEFAULT,
    SECTION_ORDER,
    SECTION_TITLES,
    layout_for,
    path_kind_for,
)
from .legacy_import import import_json
from .registry import SD_SCRIPTS_BACKEND
from .row_packing import pack_rows, sort_specs_for_rows
from .visibility import (
    field_visibility,
    group_visibility,
    resolve_values,
    section_of,
    section_visibility,
)


def _accelerate_launch_flags(values: dict) -> list:
    """Build the `accelerate launch [flags] <script>` flags that must sit
    ahead of the script path -- these are launcher-level options consumed by
    `accelerate` itself, not by any sd-scripts trainer, so they never belong
    in the --config_file TOML. Ported field-for-field from
    kohya_gui/class_accelerate_launch.py::AccelerateLaunch.run_cmd.
    """
    flags: list = []
    dynamo_backend = values.get("dynamo_backend")
    if dynamo_backend:
        flags += ["--dynamo_backend", dynamo_backend]

    dynamo_mode = values.get("dynamo_mode")
    if dynamo_mode:
        flags += ["--dynamo_mode", dynamo_mode]

    if values.get("dynamo_use_fullgraph"):
        flags.append("--dynamo_use_fullgraph")

    if values.get("dynamo_use_dynamic"):
        flags.append("--dynamo_use_dynamic")

    flags += split_extra_args(values.get("extra_accelerate_launch_args"))

    gpu_ids = values.get("gpu_ids") or ""
    if gpu_ids:
        flags += ["--gpu_ids", gpu_ids]

    main_process_port = int(values.get("main_process_port") or 0)
    if main_process_port > 0:
        flags += ["--main_process_port", str(main_process_port)]

    mixed_precision = values.get("mixed_precision")
    if mixed_precision:
        flags += ["--mixed_precision", mixed_precision]

    if values.get("multi_gpu"):
        flags.append("--multi_gpu")

    num_processes = int(values.get("num_processes") or 0)
    if num_processes > 0:
        flags += ["--num_processes", str(num_processes)]

    num_machines = int(values.get("num_machines") or 0)
    if num_machines > 0:
        flags += ["--num_machines", str(num_machines)]

    num_cpu_threads_per_process = int(values.get("num_cpu_threads_per_process") or 0)
    if num_cpu_threads_per_process > 0:
        flags += ["--num_cpu_threads_per_process", str(num_cpu_threads_per_process)]

    return flags


def check_run_directories(values: dict, headless: bool) -> bool:
    """Same pre-run directory checks as the v1 tabs: the logging dir must be
    writable (created when missing) and the output dir required and writable."""
    logging_dir = values.get("logging_dir")
    if logging_dir and not validate_folder_path(
        logging_dir, can_be_written_to=True, create_if_not_exists=True
    ):
        return False
    return require_writable_directory(values.get("output_dir"), headless=headless)


def with_prompt_file(run_config: dict, output_dir: str) -> dict:
    """`run_config` with its `sample_prompts` text written to
    `<output_dir>/sample/prompt.txt` and replaced by that path: the widget holds
    the prompts themselves, the trainer wants a file. This is the one place the
    file is written, as v1 does when it builds its TOML; Save and re-deriving
    leave the widget's text alone."""
    prompts = run_config.get("sample_prompts")
    # An opened run TOML holds the path of the prompt file it wrote: keep it, as
    # writing the path as prompt text would overwrite the prompts in that file.
    if not prompts or os.path.isfile(str(prompts).strip()):
        return run_config
    path = create_prompt_file(run_config["sample_prompts"], output_dir)
    return {**run_config, "sample_prompts": path}


def write_run_toml(run_config: dict, output_dir: str, training_type: str) -> str:
    """Write the run config (real values, secrets included: the trainer reads
    it) into the output dir and return its path. Never print this file as is;
    use `print_command_and_toml`, which redacts secrets."""
    run_config = with_prompt_file(run_config, output_dir)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    toml_path = os.path.join(output_dir, f"config_{training_type}_v2-{ts}.toml")
    with open(toml_path, "w", encoding="utf-8") as f:
        toml.dump(run_config, f)
    return toml_path


def missing_required_fields(registry: FieldRegistry, values: dict) -> list[str]:
    """Labels of the fields that are always required for a real run but
    silently default to "" when a user clicks Train/Print without ever loading
    a preset (fresh page, or Save-as/New-tab with a blank form). Their absence
    doesn't fail fast in v2 -- it surfaces as an opaque traceback from deep
    inside sd-scripts (e.g. dreambooth_dataset.py's `assert resolution is not
    None`) or, worse, a silently-wrong run (blank output_dir falling back to
    the OS temp dir). Only check fields the registry actually declares, since
    not every training type uses all of them (e.g. LeCo has no
    resolution/train_data_dir).

    A dataset config names the image folders itself (and Anima LLLite's derive
    clears `train_data_dir` when one is set), so it satisfies the image folder.
    """
    checks = (
        ("pretrained_model_name_or_path", "Pretrained model name or path"),
        ("train_data_dir", "Image folder"),
        ("resolution", "Resolution"),
        ("output_dir", "Output directory"),
    )
    field_names = {spec.name for spec in registry}
    missing = []
    for name, label in checks:
        if name == "train_data_dir" and values.get("dataset_config"):
            continue
        if name in field_names and not str(values.get(name) or "").strip():
            missing.append(label)
    return missing


def strip_path_values(values: dict) -> dict:
    """`values` with the whitespace around every path field removed, so the
    folder check, the run config and the TOML write all see the same path (a
    trailing space is a different folder on Linux)."""
    return {
        name: (
            value.strip() if isinstance(value, str) and path_kind_for(name) else value
        )
        for name, value in values.items()
    }


# v1 checks the N_name layout of the image folders before these tabs train.
IMAGE_FOLDER_TRAINING_TYPES = ("lora", "dreambooth", "textual_inversion")


def image_folder_layout_ok(values: dict, training_type: str) -> bool:
    """v1's pre-train check (0ca7e6d7, GH #3374): without a dataset config,
    the image and regularisation folders must be the parent of `N_name`
    folders, or sd-scripts only says "No data found". The reason is logged
    by `verify_image_folder_pattern`; the caller tells the person."""
    if training_type not in IMAGE_FOLDER_TRAINING_TYPES or values.get("dataset_config"):
        return True
    return all(
        verify_image_folder_pattern(values.get(name), headless=True, label=label)
        for name, label in (
            ("train_data_dir", "Image folder"),
            ("reg_data_dir", "Regularisation folder"),
        )
    )


def input_set_updates(
    on_input_set: dict, targets: list, value, previous=None, current=None
) -> list:
    """The updates for `targets` (field names) when `value` is picked in a
    field with `on_input_set`: the new values it sets, no change otherwise.

    With `previous` (the option picked before) and `current` (the targets'
    values now, in order), a target is set only while it still holds what
    `previous` set, so a value a person edited is kept.
    """
    changes = on_input_set.get(value, {})
    was = on_input_set.get(previous, {}) if previous is not None else None
    current = current or [None] * len(targets)
    return [
        (
            gr.update(value=changes[name])
            if name in changes and (was is None or (name in was and was[name] == now))
            else gr.update()
        )
        for name, now in zip(targets, current)
    ]


def pick_save_path(path: str, save_as: bool, headless: bool) -> str:
    """The file to save to; "" for none. A native dialog only when a person
    is at the machine: headless never opens one (v1 hides the buttons), it
    needs a typed path."""
    if path and not save_as:
        return _toml_beside_json(path)
    if headless:
        gr.Warning("Headless: type the config file path to save to.")
        return ""
    return _toml_beside_json(
        get_saveasfile_path(
            path, defaultextension=".toml", extension_name="TOML files (*.toml)"
        )
    )


def _toml_beside_json(path: str) -> str:
    """`path`, or for a classic `.json` config the `.toml` next to it: Save writes
    TOML, and neither GUI could read a `.json` holding it. An existing `.toml` is
    not replaced unasked: "" and a warning."""
    stem, ext = os.path.splitext(path or "")
    if ext.lower() != ".json":
        return path
    target = f"{stem}.toml"
    if os.path.exists(target):
        gr.Warning(
            f"Not saved: {target} already exists. To replace it, put that path in "
            "the config file box and save again."
        )
        return ""
    gr.Info(f"Saving to {target}. The .json file is not changed.")
    return target


def pick_open_path(path: str, headless: bool) -> str:
    """The existing file to open; "" for none. Never a dialog when headless."""
    if path and os.path.isfile(path):
        return path
    if headless:
        gr.Warning(
            "Headless: type the path of an existing config file to open."
            if not path
            else f"Config file not found: {path}"
        )
        return ""
    path = get_file_path(
        path, default_extension=".toml .json", extension_name="TOML/JSON files"
    )
    return path if path and os.path.isfile(path) else ""


def load_form_file(
    registry: FieldRegistry, training_type: str, default_arch: str, path: str
) -> tuple:
    """(values, architecture, unrecognized legacy keys) of the config file at
    `path`: a v1 `.json` goes through the legacy import (the same path for Open
    and for a preset), anything else is the trainer's own TOML. A `.json` gives
    only the keys the file holds: v1 keeps the form's value for a key a file
    omits (a preset has no model or folder paths), so the others are left out."""
    if path.lower().endswith(".json"):
        result = import_json(path, training_type=training_type)
        values = {k: v for k, v in result.values.items() if k in result.supplied_keys}
        return values, result.architecture, list(result.unrecognized_keys)
    values = load_config(registry, path)
    return values, values.get("architecture", default_arch), []


def form_updates(specs: list, values: dict, arch_key: str) -> list:
    """One update per spec that puts `values` into the form. An architecture-
    scoped dropdown gets its choices in the same update as its value, so the
    value is always one of the choices on the page."""
    updates = []
    for spec in specs:
        # Saved configs never hold secrets (config_io.save_config), so a
        # file without one must not blank what was typed into the field.
        if is_secret_key(spec.name) and not values.get(spec.name):
            updates.append(gr.update())
            continue
        if spec.name not in values:  # a file that omits the key: keep the form's
            updates.append(gr.update())
            continue
        update = {"value": values.get(spec.name)}
        if spec.name in BIG_RANK_FIELDS:
            # The event chained after Open reads every field: a LyCORIS rank
            # above 512 must arrive with its raised maximum or Gradio rejects it.
            update["maximum"] = slider_maximum(spec, values)
        if spec.choices_for_arch is not None:
            update["choices"] = spec.choices_for(arch_key)
            update["value"] = spec.choice_for_arch(arch_key, update["value"])
        updates.append(gr.update(**update))
    return updates


def _specs_for_layout(registry: FieldRegistry) -> list[FieldSpec]:
    """All registry fields except architecture (which is a top-level control)."""
    out = []
    for spec in registry:
        if spec.gui_only and spec.name == "architecture":
            continue
        out.append(spec)
    return out


def _group_specs_by_section(
    specs: list[FieldSpec],
) -> OrderedDict[str, list[FieldSpec]]:
    buckets: dict[str, list[FieldSpec]] = {s: [] for s in SECTION_ORDER}
    extra: dict[str, list[FieldSpec]] = {}
    for spec in specs:
        section = section_of(spec)
        if section not in buckets:
            extra.setdefault(section, []).append(spec)
        else:
            buckets[section].append(spec)
    ordered: OrderedDict[str, list[FieldSpec]] = OrderedDict()
    for s in SECTION_ORDER:
        if buckets[s]:
            ordered[s] = buckets[s]
    for s, items in extra.items():
        ordered[s] = items
    return ordered


def build_training_tab(
    registry: FieldRegistry,
    derive: Callable[[dict, str], dict],
    training_type: str,
    arch_choices: list,
    arch_scripts: dict,
    headless: bool = False,
    config=None,
    config_placeholder: str = "",
    default_arch: str = "sd15",
    required_cli_fields: frozenset | None = None,
    description: str = "",
):
    """Build one full training tab. Returns (architecture, ordered_names, ordered_components).

    ``required_cli_fields``: optional set of arg names that must appear on
    argv (not only in --config_file TOML) — used by LeCo for prompts_file.

    ``description``: the one line shown at the top of the tab (v1's wording).
    """

    with gr.Column(elem_classes=["v2-training-tab"]):
        if description:
            gr.Markdown(description, elem_classes=["v2-tab-description"])

        with (
            gr.Accordion("Configuration File", open=False, elem_classes=["v2-config"]),
            gr.Row(),
        ):
            config_file_name = gr.Textbox(
                label="Config file",
                value="",
                placeholder=config_placeholder or f"./config_{training_type}_v2.toml",
            )
            button_open = gr.Button("Open")
            button_save = gr.Button("Save")
            button_save_as = gr.Button("Save as")

        with gr.Row(elem_classes=["v2-toolbar"]):
            architecture = gr.Dropdown(
                choices=arch_choices,
                value=default_arch if default_arch in arch_choices else arch_choices[0],
                label="Architecture",
                elem_id=f"v2_{training_type}_architecture",
                scale=2,
                # One choice (Anima LLLite) leaves nothing to pick.
                visible=len(arch_choices) > 1,
            )
            presets = (
                gr.Dropdown(
                    label="Presets",
                    choices=preset_choices(training_type),
                    value=NO_PRESET,
                    elem_id=f"v2_{training_type}_presets",
                    scale=2,
                )
                if training_type in PRESET_FOLDERS
                else None
            )
            gr.Textbox(
                label="Filter parameters",
                placeholder="Type to filter…",
                value="",
                elem_id=f"v2_{training_type}_filter",
                elem_classes=["v2-filter"],
                scale=3,
            )
            # Click and Esc handling live in assets/js/v2_filter.js, with the
            # rest of the filter, so this button needs no Python event.
            gr.Button(
                "✕",
                elem_id=f"v2_{training_type}_filter_clear",
                elem_classes=["v2-filter-clear"],
                scale=0,
                min_width=0,
            )

        # One line when the model's name points at another architecture; it
        # never changes the dropdown (arch_suggestion.py).
        suggestion = gr.Markdown(
            visible=False,
            elem_id=f"v2_{training_type}_arch_suggestion",
            elem_classes=["v2-arch-suggestion"],
        )

        layout_specs = _specs_for_layout(registry)
        by_section = _group_specs_by_section(layout_specs)

        # Visibility is decided before anything is built, so every component
        # (and the row, section and Browse button around it) is created with
        # the right `visible` and the first page load already shows only what
        # the default architecture uses.
        arch_default = architecture.value
        # What config.toml sets: the form starts with it (a v1 file carries over).
        from_config = config_defaults(config, training_type, arch_choices, arch_default)
        initial_specs = [s for s in registry if s.name != "architecture"]
        initial_raw = resolve_values(
            initial_specs,
            arch_default,
            {s.name: initial_value(s, from_config.initial) for s in initial_specs},
        )
        initial_visible = field_visibility(initial_specs, arch_default, initial_raw)

        components: dict = {}
        path_buttons: dict = {}
        path_rows: dict = {}
        section_accordions: dict = {}
        row_groups: list = []  # (Row/Column, [field names]) in build order
        filter_haystack: dict[str, str] = {}
        filter_sections: dict[str, str] = {}

        for section, section_specs in by_section.items():
            title = SECTION_TITLES.get(section, section.replace("_", " ").title())
            is_open = section in OPEN_BY_DEFAULT
            section_id = f"v2_{training_type}_section_{section}"
            with gr.Accordion(
                title,
                open=is_open,
                visible=any(initial_visible[s.name] for s in section_specs),
                elem_classes=["v2-section", f"v2-section-{section}"],
                elem_id=section_id,
            ) as acc:
                section_accordions[section] = acc
                if section == ESSENTIALS_SECTION:
                    # In the order of the ESSENTIALS table, packed by width.
                    order = ESSENTIALS[training_type]
                    section_rows = pack_rows(
                        sorted(section_specs, key=lambda s: order.index(s.name)),
                        ignore_row_keys=True,
                    )
                else:
                    # Cluster shared row keys before packing (registry order is alpha)
                    section_rows = pack_rows(sort_specs_for_rows(section_specs))
                for row_specs in section_rows:
                    # "v2-row-group" is always present (Row or Column) so a
                    # packed row whose fields are all hidden (by architecture
                    # or by the filter) collapses instead of leaving an empty
                    # slim box.
                    group_names = [s.name for s in row_specs]
                    group_visible = any(initial_visible[n] for n in group_names)
                    ctx = (
                        gr.Row(
                            elem_classes=["v2-field-row", "v2-row-group"],
                            visible=group_visible,
                        )
                        if len(row_specs) > 1
                        else gr.Column(
                            elem_classes=["v2-row-group"], visible=group_visible
                        )
                    )
                    row_groups.append((ctx, group_names))
                    with ctx:
                        for spec in row_specs:
                            # Single-spec registry so build_components stays pure
                            single = type(registry)([spec])
                            kind = path_kind_for(spec.name)
                            # Fields with a legacy Browse-dialog equivalent get an
                            # inner Row pairing the field with a "📁 Browse"
                            # button (kohya_gui/common_gui.get_folder_path /
                            # get_any_file_path — same native dialogs the
                            # legacy GUI and musubi_tuner_gui's path_field()
                            # use), instead of the bare textbox v2 rendered
                            # before. The button is tracked separately from
                            # `components` so it never enters the
                            # registry-order wiring contract.
                            path_row = (
                                gr.Row(
                                    elem_classes=["v2-path-row"],
                                    visible=initial_visible[spec.name],
                                )
                                if kind
                                else None
                            )
                            if kind:
                                path_rows[spec.name] = path_row
                            field_ctx = path_row if kind else contextlib.nullcontext()
                            with field_ctx:
                                built = build_components(
                                    single,
                                    overrides=from_config.initial,
                                    elem_id_prefix=f"v2_{training_type}",
                                    elem_classes=["v2-field"]
                                    + (
                                        # an essential field's help is shown,
                                        # not only on hover
                                        ["v2-help-inline"]
                                        if section == ESSENTIALS_SECTION
                                        else []
                                    ),
                                    visible=initial_visible[spec.name],
                                    arch_key=arch_default,
                                )
                                if kind:
                                    textbox = next(iter(built.values()))
                                    textbox.scale = 1
                                    # The text is the accessible name; the
                                    # icon is drawn by CSS (style_v2.css).
                                    browse_text = (
                                        "Browse for a folder"
                                        if kind == "folder"
                                        else "Browse for a file"
                                    )
                                    # scale=0 means "don't flex-grow, size to
                                    # content/min_width" in Gradio; scale=1
                                    # (like the textbox) would claim an equal
                                    # share of the row instead of staying a
                                    # compact icon button.
                                    button = gr.Button(
                                        browse_text,
                                        scale=0,
                                        min_width=0,
                                        visible=initial_visible[spec.name]
                                        and not headless,
                                        elem_classes=[
                                            "v2-path-browse",
                                            f"v2-path-browse-{kind}",
                                        ],
                                    )
                                    fn = (
                                        get_folder_path
                                        if kind == "folder"
                                        else get_any_file_path
                                    )
                                    button.click(
                                        fn=fn,
                                        inputs=[textbox],
                                        outputs=[textbox],
                                        show_progress=False,
                                    )
                                    path_buttons[spec.name] = button
                            for name, comp in built.items():
                                components[name] = comp
                                lay = layout_for(name)
                                label = spec.label or lay.label or name
                                info = spec.info or lay.info or ""
                                field_id = f"v2_{training_type}_{name}"
                                filter_haystack[field_id] = f"{name} {label} {info}"
                                filter_sections[field_id] = section_id

            if (
                section == ESSENTIALS_SECTION
                and training_type in DATASET_PREPARATION_TYPES
            ):
                # v1's folder builder, closed, right after Essentials. Its
                # "Copy info" button fills fields built further down, so the
                # accordion is made here and filled once they exist.
                with gr.Accordion(
                    "Dataset Preparation",
                    open=False,
                    elem_classes=["v2-section", "v2-section-dataset-prep"],
                    elem_id=f"v2_{training_type}_dataset_prep",
                ) as dataset_prep:
                    pass

        if training_type in DATASET_PREPARATION_TYPES:
            with dataset_prep:
                build_dataset_preparation(training_type, components, headless, config)

        # Haystack for filter JS (escaped into a data attribute)
        hay_attr = html.escape(json.dumps(filter_haystack), quote=True)
        sec_attr = html.escape(json.dumps(filter_sections), quote=True)
        gr.HTML(
            value=(
                f'<div style="display:none" class="v2-filter-map" '
                f'data-v2-filter-map="{hay_attr}" '
                f'data-v2-section-map="{sec_attr}"></div>'
            ),
            visible=True,
            elem_classes=["v2-filter-map-host"],
        )

        # Sticky at the bottom of the tab (assets/style_v2.css), so Start is in
        # reach however far down the page the person is.
        with gr.Row(elem_classes=["v2-action-bar"]):
            executor = CommandExecutor(headless=headless)
            button_print = gr.Button("Print training command")
            button_save_config = gr.Button("Save config")
        if training_type in TENSORBOARD_TYPES:
            build_tensorboard(components, headless)
        run_state = gr.Textbox(value="0", visible=False)

    ordered_names = [n for n in registry.names() if n != "architecture"]
    missing = [n for n in ordered_names if n not in components]
    if missing:
        raise RuntimeError(
            f"tab_builder failed to create components for: {missing[:10]}..."
        )
    ordered_components = [components[n] for n in ordered_names]
    ordered_specs = [registry[n] for n in ordered_names]

    # Accordion list in section order for arch visibility
    section_keys = list(section_accordions.keys())
    section_components = [section_accordions[k] for k in section_keys]
    # Browse buttons hide alongside their field so an arch-hidden field never
    # leaves an orphaned, useless button visible next to it. The wrapping Row
    # itself must also be toggled -- toggling only the child Textbox/Button
    # can leave the Row's own flex box stuck at a stale size (observed as an
    # orphaned Browse button with no visible field when a path field flips
    # from hidden to visible after the initial render).
    path_button_names = [n for n in ordered_names if n in path_buttons]
    path_button_components = [path_buttons[n] for n in path_button_names]
    path_row_components = [path_rows[n] for n in path_button_names]
    # Packed rows (and single-field columns) hide with their last visible
    # field, so a row of hidden fields leaves no blank gap.
    group_components = [g for g, _ in row_groups]
    group_names = [names for _, names in row_groups]

    def apply_visibility(arch_key, *component_values):
        raw_values = resolve_values(
            ordered_specs, arch_key, dict(zip(ordered_names, component_values))
        )
        field_visible = field_visibility(ordered_specs, arch_key, raw_values)
        field_updates = []
        for spec in ordered_specs:
            update = {"visible": field_visible[spec.name]}
            if spec.widget is Widget.SLIDER and spec.name in BIG_RANK_FIELDS:
                # Only the maximum: a value is never echoed back (v1's #3606
                # race), and Gradio checks Train/Save against this maximum.
                update["maximum"] = slider_maximum(spec, raw_values)
            if spec.choices_for_arch is not None:
                # Offer only this architecture's choices, and move off a value
                # (e.g. a Flux LoRA type on sd15) that it does not offer.
                update["choices"] = spec.choices_for(arch_key)
                update["value"] = raw_values[spec.name]
            field_updates.append(gr.update(**update))
        section_visible = section_visibility(ordered_specs, field_visible)
        section_updates = [gr.update(visible=section_visible[k]) for k in section_keys]
        # No native Browse dialog when headless (v1 hides them too).
        button_updates = [
            gr.update(visible=field_visible[n] and not headless)
            for n in path_button_names
        ]
        row_updates = [gr.update(visible=field_visible[n]) for n in path_button_names]
        group_updates = [
            gr.update(visible=v) for v in group_visibility(group_names, field_visible)
        ]
        return (
            field_updates
            + section_updates
            + button_updates
            + row_updates
            + group_updates
        )

    arch_outputs = (
        ordered_components
        + section_components
        + path_button_components
        + path_row_components
        + group_components
    )
    # Components whose current value some spec's visibility depends on must
    # also trigger a recompute (not just the architecture dropdown) -- e.g. a
    # LoRA_type dropdown controlling conv_dim's visibility. Empty for tabs
    # where no FieldSpec sets visible_when (a pure no-op, same as before).
    visibility_dep_names: set = set()
    for spec in ordered_specs:
        if spec.visible_when is not None:
            visibility_dep_names.update(spec.visible_when.deps)
    visibility_trigger_components = [
        components[n] for n in ordered_names if n in visibility_dep_names
    ]

    # One event for every trigger: each event carries every field in and out,
    # and a page with an event apiece takes seconds longer to serve (Gradio
    # builds its API description per event, and its own startup check times out).
    gr.on(
        triggers=[architecture.change]
        + [trigger.change for trigger in visibility_trigger_components],
        fn=apply_visibility,
        inputs=[architecture] + ordered_components,
        outputs=arch_outputs,
    )

    # A pick in a field with `on_input_set` sets other fields. `.input` fires
    # on a person's pick only, so Open never overwrites a loaded value.
    for spec in ordered_specs:
        if spec.on_input_set:
            targets = sorted({n for sets in spec.on_input_set.values() for n in sets})
            components[spec.name].input(
                fn=lambda value, sets=spec.on_input_set, names=targets: (
                    input_set_updates(sets, names, value)
                ),
                inputs=[components[spec.name]],
                outputs=[components[n] for n in targets],
                show_progress=False,
            )

    # The architecture's own `on_input_set` is its per-architecture defaults.
    # They go only to fields still at the previous architecture's value, so the
    # tab remembers the architecture it is on: the pick sets it, and Open (which
    # fires no `.input`) sets it to the loaded file's.
    arch_sets = from_config.arch_sets
    arch_targets = (
        sorted({n for sets in arch_sets.values() for n in sets}) if arch_sets else []
    )
    arch_memory = gr.State(architecture.value)
    if arch_sets:
        arch_target_components = [components[n] for n in arch_targets]

        def apply_architecture_defaults(arch_key, previous, *current):
            updates = input_set_updates(
                arch_sets, arch_targets, arch_key, previous, list(current)
            )
            return updates + [arch_key]

        architecture.input(
            fn=apply_architecture_defaults,
            inputs=[architecture, arch_memory] + arch_target_components,
            outputs=arch_target_components + [arch_memory],
            show_progress=False,
        )

    # The notice follows the model name and the picked architecture; it only
    # shows text, it never sets the architecture.
    def show_suggestion(model, arch_key):
        notice = suggestion_notice(model, arch_key, arch_choices)
        return gr.update(value=notice, visible=bool(notice))

    if len(arch_choices) > 1 and "pretrained_model_name_or_path" in components:
        model_field = components["pretrained_model_name_or_path"]
        gr.on(
            triggers=[model_field.change, architecture.change],
            fn=show_suggestion,
            inputs=[model_field, architecture],
            outputs=[suggestion],
            show_progress="hidden",
        )

    # The live filter (typing, the clear button, Esc) runs entirely in the
    # browser: see assets/js/v2_filter.js.

    def _build_values(arch_key, *component_values):
        raw = dict(zip(ordered_names, component_values))
        raw["architecture"] = arch_key
        raw = strip_path_values(raw)
        raw.update(derive(raw, arch_key))
        return raw

    def do_save(arch_key, path, save_as, *component_values):
        values = _build_values(arch_key, *component_values)
        path = pick_save_path(path, save_as, headless)
        if not path:
            return gr.Textbox()
        save_config(registry, values, path)
        return gr.Textbox(value=path)

    def load_into_form(path):
        """The form updates of the file at `path`, and its architecture. Legacy
        keys v2 does not know are named in a warning, as for Open."""
        values, arch_key, unrecognized = load_form_file(
            registry, training_type, default_arch, path
        )
        if unrecognized:
            gr.Warning(
                "Ignored legacy keys not recognized by v2: " + ", ".join(unrecognized)
            )
        return form_updates(ordered_specs, values, arch_key), arch_key

    def do_open(path):
        path = pick_open_path(path, headless)
        if not path:
            return (
                [gr.Textbox()]
                + [gr.update() for _ in ordered_components]
                + [gr.Dropdown(), gr.update()]
            )
        updates, arch_key = load_into_form(path)
        return (
            [gr.Textbox(value=path)] + updates + [gr.Dropdown(value=arch_key), arch_key]
        )

    def do_train(arch_key, print_only, *component_values):
        values = _build_values(arch_key, *component_values)
        missing = missing_required_fields(registry, values)
        if missing:
            gr.Warning(
                "Cannot start training -- missing required field(s): "
                + ", ".join(missing)
                + ". Did you forget to open a config file (Open button) before training?"
            )
            return gr.Button(), gr.Button(), gr.Textbox()
        if not image_folder_layout_ok(values, training_type):
            gr.Warning(
                "Image folder layout: it must be the parent of folders named "
                "<repeats>_<name> (e.g. 10_my_concept). See "
                "docs/image_folder_structure.md; the log lists what was found."
            )
            return gr.Button(), gr.Button(), gr.Textbox()
        problem = extra_args_problem(
            {
                "Additional parameters": values.get("additional_parameters"),
                "Extra accelerate launch arguments": values.get(
                    "extra_accelerate_launch_args"
                ),
            }
        )
        if problem:
            gr.Warning(problem)
            return gr.Button(), gr.Button(), gr.Textbox()
        run_config = build_run_config(
            registry,
            values,
            arch_key=arch_key,
            training_type=training_type,
            zero_survives_false=training_type in ("dreambooth", "finetune"),
        )

        if not check_run_directories(values, headless):
            return gr.Button(), gr.Button(), gr.Textbox()
        toml_path = write_run_toml(run_config, values["output_dir"], training_type)

        script = arch_scripts.get(arch_key, next(iter(arch_scripts.values())))
        run_cmd = (
            list(SD_SCRIPTS_BACKEND.launcher)
            + _accelerate_launch_flags(values)
            + [os.path.join(SD_SCRIPTS_BACKEND.script_root, script)]
        )
        # Some trainers declare required=True CLI args that argparse enforces
        # before --config_file is read (e.g. LeCo --prompts_file).
        if required_cli_fields:
            for field_name in required_cli_fields:
                value = run_config.get(field_name) or values.get(field_name)
                if value:
                    run_cmd += [f"--{field_name}", str(value)]
        run_cmd += [
            SD_SCRIPTS_BACKEND.config_file_flag,
            toml_path,
        ]
        # Last, so they win over the TOML, as in v1.
        run_cmd += split_extra_args(values.get("additional_parameters"))

        if print_only:
            # Console and logs/print_command.txt, secrets redacted, as in v1.
            print_command_and_toml(run_cmd, toml_path)
            gr.Info(html.escape(redact_command(run_cmd), quote=False))
            return gr.Button(), gr.Button(), gr.Textbox()

        executor.execute_command(run_cmd=run_cmd, env=setup_environment())
        return (
            gr.Button(visible=False or headless),
            gr.Button(visible=True),
            gr.Textbox(value=str(time.time())),
        )

    for save_button in (button_save, button_save_config):
        save_button.click(
            do_save,
            inputs=[
                architecture,
                config_file_name,
                gr.Checkbox(value=False, visible=False),
            ]
            + ordered_components,
            outputs=[config_file_name],
        )
    button_save_as.click(
        do_save,
        inputs=[architecture, config_file_name, gr.Checkbox(value=True, visible=False)]
        + ordered_components,
        outputs=[config_file_name],
    )
    button_open.click(
        do_open,
        inputs=[config_file_name],
        outputs=[config_file_name] + ordered_components + [architecture, arch_memory],
    ).then(
        fn=apply_visibility,
        inputs=[architecture] + ordered_components,
        outputs=arch_outputs,
    )

    def do_load_preset(name):
        """Load the picked preset the way Open loads a .json file."""
        if name == NO_PRESET:
            return [gr.update() for _ in ordered_components] + [
                gr.Dropdown(),
                gr.update(),
            ]
        updates, arch_key = load_into_form(preset_path(training_type, name))
        return updates + [gr.Dropdown(value=arch_key), arch_key]

    if presets is not None:
        # .input: a person's pick only, never a value set by Open.
        presets.input(
            do_load_preset,
            inputs=[presets],
            outputs=ordered_components + [architecture, arch_memory],
        ).then(
            fn=apply_visibility,
            inputs=[architecture] + ordered_components,
            outputs=arch_outputs,
        )

    button_print.click(
        do_train,
        inputs=[architecture, gr.Checkbox(value=True, visible=False)]
        + ordered_components,
        outputs=[executor.button_run, executor.button_stop_training, run_state],
    )
    executor.button_run.click(
        do_train,
        inputs=[architecture, gr.Checkbox(value=False, visible=False)]
        + ordered_components,
        outputs=[executor.button_run, executor.button_stop_training, run_state],
        show_progress=False,
    )

    # run_state's value changes on every real (non-print) launch; that change
    # event drives wait_for_training_to_end, which blocks until the
    # subprocess exits and then flips the buttons back -- same run_state
    # relay the legacy *_gui.py tabs use (e.g. kohya_gui/lora_gui.py's
    # run_state.change wiring) so Start training reliably flips to Stop
    # training and back.
    run_state.change(
        fn=executor.wait_for_training_to_end,
        outputs=[executor.button_run, executor.button_stop_training],
    )
    executor.button_stop_training.click(
        executor.kill_command,
        outputs=[executor.button_run, executor.button_stop_training],
    )

    return architecture, ordered_names, ordered_components
