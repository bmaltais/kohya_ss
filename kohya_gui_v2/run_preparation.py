"""Turn the form's values into one run that is ready to launch.

Both Print, Start training and Add to queue go through `prepare_run`: it checks
the form and fixes the run's settings. Nothing is written until
`PreparedRun.write`, called when the run starts or is printed: the run TOML can
hold a token, so a run that never starts leaves none behind. It never touches
the page: a form that cannot run raises `RunNotReady`, and the tab shows the
message.
"""

from __future__ import annotations

import argparse
import itertools
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

from kohya_gui.class_sample_images import create_prompt_file
from kohya_gui.common_gui import (
    require_writable_directory,
    effective_attn_mode,
    training_attn_mode_problem,
    validate_folder_path,
    verify_image_folder_pattern,
)
from kohya_gui.custom_logging import setup_logging
from kohya_gui.extra_args import extra_args_problem, split_extra_args
from kohya_gui.toml_dump import dump_toml

from .config_io import build_run_config
from .fields import FieldRegistry
from .multi_resolution import MultiResolutionError, Size, dataset_config, training_sizes
from .registry import SD_SCRIPTS_BACKEND

log = setup_logging()


class LaunchCommand(NamedTuple):
    argv: list[str]
    toml_path: str


@dataclass(frozen=True)
class PreparedRun:
    """Everything a launch needs, fixed when the run was prepared. The settings
    and the arguments can hold a token, so they stay out of the repr."""

    name: str  # the model files are saved under this name...
    training_type: str
    output_dir: str  # ...in this folder
    config_dir: str  # where the run TOML goes
    run_config: dict = field(repr=False)
    launcher_args: tuple[str, ...] = field(repr=False)  # up to the script's own
    extra_args: tuple[str, ...] = field(repr=False)
    # Training sizes from Extra resolutions, smallest first; empty for one size.
    sizes: tuple[Size, ...] = ()

    def write(self) -> LaunchCommand:
        """Write the run's own TOML and prompt file (and, with several sizes,
        its dataset config, read from the folders as they are now); return its
        command."""
        datasets = (
            dataset_config(self.run_config, self.sizes, self.training_type)
            if self.sizes
            else None
        )
        toml_path = write_run_toml(
            self.run_config, self.config_dir, self.training_type, datasets
        )
        return LaunchCommand(
            [
                *self.launcher_args,
                SD_SCRIPTS_BACKEND.config_file_flag,
                toml_path,
                *self.extra_args,  # last, so they win over the TOML, as in v1
            ],
            toml_path,
        )


class RunNotReady(Exception):
    """The form cannot run. `message` is for the person; it is empty when the
    check that refused has already told them (a folder dialog or the log)."""

    def __init__(self, message: str = ""):
        super().__init__(message)
        self.message = message


def network_args_problem(run_config: dict) -> str:
    """What is wrong with the run's `network_args`, or "": sd-scripts splits every
    token at "=" and crashes with a bare ValueError, only after it has loaded the
    models and cached the latents, on one that has none."""
    for token in run_config.get("network_args") or []:
        if "=" not in str(token):
            return (
                f"Network args: '{token}' is not key=value; write key=value "
                "with no spaces."
            )
    return ""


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


def with_prompt_file(run_config: dict, output_dir: str, file_name: str) -> dict:
    """`run_config` with its `sample_prompts` text written to
    `<output_dir>/sample/<file_name>` and replaced by that path: the widget holds
    the prompts themselves, the trainer wants a file. This is the one place the
    file is written, as v1 does when it builds its TOML; Save and re-deriving
    leave the widget's text alone."""
    prompts = run_config.get("sample_prompts")
    # An opened run TOML holds the path of the prompt file it wrote: keep it, as
    # writing the path as prompt text would overwrite the prompts in that file.
    if not prompts or os.path.isfile(str(prompts).strip()):
        return run_config
    path = create_prompt_file(run_config["sample_prompts"], output_dir, file_name)
    return {**run_config, "sample_prompts": path}


def write_run_toml(
    run_config: dict,
    output_dir: str,
    training_type: str,
    datasets: dict | None = None,
) -> str:
    """Write the run config (real values, secrets included: the trainer reads
    it) into the output dir and return its path. Never print this file as is;
    use `print_command_and_toml`, which redacts secrets.

    `datasets` (the dict of `dataset_config`) is written beside it as
    `<stem>_dataset.toml`, and the run config's `dataset_config` points at it.

    Each run has files of its own, so runs queued one after another into one
    folder cannot overwrite each other's: the TOML takes a free name (the stamp
    only has one-second resolution) and the prompt file is named after it.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"config_{training_type}_v2-{stamp}"
    for attempt in itertools.count(1):
        stem_try = stem if attempt == 1 else f"{stem}-{attempt}"
        toml_path = os.path.join(output_dir, f"{stem_try}.toml")
        try:
            f = open(toml_path, "x", encoding="utf-8")
        except FileExistsError:
            continue
        break
    with f:
        run_config = with_prompt_file(run_config, output_dir, f"{stem_try}.txt")
        if datasets is not None:
            dataset_path = os.path.join(output_dir, f"{stem_try}_dataset.toml")
            with open(dataset_path, "w", encoding="utf-8") as dataset_file:
                dump_toml(datasets, dataset_file)
            log.info(f"Dataset config file: {dataset_path}")
            run_config = {**run_config, "dataset_config": dataset_path}
        dump_toml(run_config, f)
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


def _saved_as(values: dict, extra_args: list[str]) -> tuple[str, str]:
    """(output name, output folder) the trainer will save to: Additional
    parameters win over the form."""
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    parser.add_argument("--output_name", default=values.get("output_name"))
    parser.add_argument("--output_dir", default=values.get("output_dir"))
    try:
        saved, _ = parser.parse_known_args(extra_args)
    except argparse.ArgumentError as problem:  # the flag without its value
        raise RunNotReady(f"Additional parameters: {problem}") from None
    # sd-scripts calls the model "last" when it has no name.
    return str(saved.output_name or "").strip() or "last", saved.output_dir


# Arguments that say what to train on. The dataset config is built from the form
# and wins over them (or they over it), so typed in Additional parameters they
# cannot go with Extra resolutions.
_DATASET_ARGUMENTS = frozenset(
    {
        "--conditioning_data_dir",
        "--dataset_class",
        "--dataset_config",
        "--in_json",
        "--reg_data_dir",
        "--resolution",
        "--skip_image_resolution",
        "--train_data_dir",
    }
)


def extra_resolution_sizes(
    values: dict, run_config: dict, training_type: str, extra_args: list[str]
) -> tuple[Size, ...]:
    """The sizes of Extra resolutions (none when it is blank). Raises
    `RunNotReady` when they cannot make a dataset config: an entry that does not
    parse, a Dataset config file, Dataset class or argument in Additional
    parameters that also says what to train on, or no image folder found."""
    try:
        sizes = training_sizes(values)
        if sizes:
            for name, label in (
                ("dataset_config", "Dataset config file"),
                ("dataset_class", "Dataset class"),
            ):
                if values.get(name):
                    raise MultiResolutionError(
                        f"Extra resolutions and {label} exclude each other: "
                        "clear one of them."
                    )
            for argument in extra_args:
                flag = argument.split("=", 1)[0]
                if flag in _DATASET_ARGUMENTS:
                    raise MultiResolutionError(
                        f"Extra resolutions ignores {flag} in Additional "
                        "parameters: set it in the form, or clear Extra "
                        "resolutions."
                    )
            dataset_config(run_config, sizes, training_type)  # the folders are there
    except MultiResolutionError as problem:
        raise RunNotReady(str(problem)) from None
    return tuple(sizes)


def prepare_run(
    registry: FieldRegistry,
    values: dict,
    *,
    arch_key: str,
    training_type: str,
    arch_scripts: dict,
    required_cli_fields: frozenset | None,
    headless: bool,
) -> PreparedRun:
    """Check `values` and fix everything the run needs. Raises `RunNotReady`
    when the form cannot run."""
    missing = missing_required_fields(registry, values)
    if missing:
        raise RunNotReady(
            "Cannot start training -- missing required field(s): "
            + ", ".join(missing)
            + ". Did you forget to open a config file (Open button) before training?"
        )
    if not image_folder_layout_ok(values, training_type):
        raise RunNotReady(
            "Image folder layout: it must be the parent of folders named "
            "<repeats>_<name> (e.g. 10_my_concept). See "
            "docs/image_folder_structure.md; the log lists what was found."
        )
    problem = extra_args_problem(
        {
            "Additional parameters": values.get("additional_parameters"),
            "Extra accelerate launch arguments": values.get(
                "extra_accelerate_launch_args"
            ),
        }
    )
    if problem:
        raise RunNotReady(problem)
    run_config = build_run_config(
        registry,
        values,
        arch_key=arch_key,
        training_type=training_type,
        zero_survives_false=training_type in ("dreambooth", "finetune"),
    )
    problem = network_args_problem(run_config)
    if problem:
        raise RunNotReady(problem)
    problem = training_attn_mode_problem(
        effective_attn_mode(
            run_config.get("attn_mode"), values.get("additional_parameters") or ""
        )
    )
    if problem:
        raise RunNotReady(problem)

    extra_args = split_extra_args(values.get("additional_parameters"))
    sizes = extra_resolution_sizes(values, run_config, training_type, extra_args)

    if not check_run_directories(values, headless):
        raise RunNotReady()
    script = arch_scripts.get(arch_key, next(iter(arch_scripts.values())))
    launcher_args = (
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
                launcher_args += [f"--{field_name}", str(value)]
    name, output_dir = _saved_as(values, extra_args)

    return PreparedRun(
        name=name,
        training_type=training_type,
        output_dir=output_dir,
        config_dir=values["output_dir"],
        run_config=run_config,
        launcher_args=tuple(launcher_args),
        extra_args=tuple(extra_args),
        sizes=sizes,
    )
