# Standard library imports
import os
import sys

# Third-party imports
import gradio as gr
from safetensors import SafetensorError, safe_open

# Local module imports
from .common_gui import (
    get_saveasfilename_path,
    get_file_path,
    scriptdir,
    list_files,
    create_refresh_button,
    setup_environment,
    warn_zero_ratio_loras,
)
from .class_tool_runner import ToolRunner
from .custom_logging import setup_logging

# Set up logging
log = setup_logging()

folder_symbol = "\U0001f4c2"  # 📂
refresh_symbol = "\U0001f504"  # 🔄
save_style_symbol = "\U0001f4be"  # 💾
document_symbol = "\U0001f4c4"  # 📄

PYTHON = sys.executable

runner = ToolRunner()

# How a LoRA names its keys. sd-scripts reads each naming with its own merge code
# (--diffusers or not); with the wrong one it skips every key and still reports success.
KOHYA_KEYS = ("lora_unet_", "lora_te")
DIFFUSERS_KEYS = (
    "transformer.",
    "diffusion_model.",
    "double_blocks.",
    "single_blocks.",
)


def lora_keys(path):
    if not path.endswith(".safetensors"):
        raise ValueError(f"{path} is not a .safetensors file")
    try:
        with safe_open(path, framework="numpy") as f:
            return list(f.keys())
    except (OSError, SafetensorError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e


def needs_diffusers_flag(flux_model, lora_models):
    """Whether this merge needs sd-scripts' --diffusers. Raises ValueError, with the
    reason for the user, when the merge would fail or leave a LoRA out."""
    keys = {path: lora_keys(path) for path in lora_models}
    if not flux_model:
        for path, names in keys.items():
            if any(".lora_A." in name for name in names):
                raise ValueError(
                    f"{path} is in Diffusers (PEFT) format, which can only be merged "
                    "into a FLUX model: select one"
                )
        return False

    formats = set()
    for path, names in keys.items():
        found = {
            diffusers
            for diffusers, prefixes in ((False, KOHYA_KEYS), (True, DIFFUSERS_KEYS))
            if any(name.startswith(prefixes) for name in names)
        }
        if not found:
            raise ValueError(
                f"{path} is not a FLUX LoRA this tool can merge (its keys look like "
                f"{names[:1]})"
            )
        formats |= found
    if len(formats) > 1:
        raise ValueError(
            "the LoRA keys mix the kohya and Diffusers formats: merge LoRAs of one "
            "format first, then merge the others into the saved model"
        )
    return True in formats


def check_model(model):
    if not model:
        return True
    if not os.path.isfile(model):
        log.info(f"The provided {model} is not a file")
        return False
    return True


def text_encoder_error(diffusers, clip_l, clip_l_save_to, t5xxl, t5xxl_save_to):
    """Why the --clip_l / --t5xxl options cannot run as given, or None. sd-scripts
    asserts the same rules, after loading the models."""
    if diffusers and (clip_l or t5xxl):
        return (
            "clip_l and t5xxl cannot be merged with Diffusers (PEFT) format LoRAs: "
            "use kohya format LoRAs"
        )
    for name, model, save_to in (
        ("clip_l", clip_l, clip_l_save_to),
        ("t5xxl", t5xxl, t5xxl_save_to),
    ):
        if bool(model) != bool(save_to):
            return f"set both the {name} model and where to save the merged {name}"
    return None


def verify_conditions(flux_model, lora_models):
    lora_models_count = sum(1 for model in lora_models if model)
    if flux_model and lora_models_count >= 1:
        return True
    elif not flux_model and lora_models_count >= 2:
        return True
    return False


class GradioFluxMergeLoRaTab:
    def __init__(self, headless=False):
        self.headless = headless
        self.build_tab()

    def build_tab(self):
        current_flux_model_dir = os.path.join(scriptdir, "outputs")
        current_save_dir = os.path.join(scriptdir, "outputs")
        current_lora_model_dir = current_flux_model_dir

        def list_flux_models(path):
            nonlocal current_flux_model_dir
            current_flux_model_dir = path
            return list(list_files(path, exts=[".safetensors"], all=True))

        def list_lora_models(path):
            nonlocal current_lora_model_dir
            current_lora_model_dir = path
            return list(list_files(path, exts=[".safetensors"], all=True))

        def list_save_to(path):
            nonlocal current_save_dir
            current_save_dir = path
            return list(list_files(path, exts=[".safetensors"], all=True))

        with gr.Tab("Merge FLUX LoRA"):
            gr.Markdown(
                "This utility can merge up to 4 LoRA into a FLUX model or alternatively merge up to 4 LoRA together."
            )

            lora_ext = gr.Textbox(value="*.safetensors", visible=False)
            lora_ext_name = gr.Textbox(value="LoRA model types", visible=False)
            flux_ext = gr.Textbox(value="*.safetensors", visible=False)
            flux_ext_name = gr.Textbox(value="FLUX model types", visible=False)

            with gr.Group(), gr.Row():
                flux_model = gr.Dropdown(
                    label="FLUX Model (Optional. Leave empty to merge the LoRAs with each other)",
                    interactive=True,
                    choices=[""] + list_flux_models(current_flux_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    flux_model,
                    lambda: None,
                    lambda: {"choices": list_flux_models(current_flux_model_dir)},
                    "open_folder_small",
                )
                flux_model_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                flux_model_file.click(
                    get_file_path,
                    inputs=[flux_model, flux_ext, flux_ext_name],
                    outputs=flux_model,
                    show_progress=False,
                )

                flux_model.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_flux_models(path)),
                    inputs=flux_model,
                    outputs=flux_model,
                    show_progress=False,
                )

            with gr.Group(), gr.Row():
                lora_a_model = gr.Dropdown(
                    label='LoRA model "A" (path to the LoRA A model)',
                    interactive=True,
                    choices=[""] + list_lora_models(current_lora_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    lora_a_model,
                    lambda: None,
                    lambda: {"choices": list_lora_models(current_lora_model_dir)},
                    "open_folder_small",
                )
                button_lora_a_model_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_lora_a_model_file.click(
                    get_file_path,
                    inputs=[lora_a_model, lora_ext, lora_ext_name],
                    outputs=lora_a_model,
                    show_progress=False,
                )

                lora_b_model = gr.Dropdown(
                    label='LoRA model "B" (path to the LoRA B model)',
                    interactive=True,
                    choices=[""] + list_lora_models(current_lora_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    lora_b_model,
                    lambda: None,
                    lambda: {"choices": list_lora_models(current_lora_model_dir)},
                    "open_folder_small",
                )
                button_lora_b_model_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_lora_b_model_file.click(
                    get_file_path,
                    inputs=[lora_b_model, lora_ext, lora_ext_name],
                    outputs=lora_b_model,
                    show_progress=False,
                )

                lora_a_model.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_lora_models(path)),
                    inputs=lora_a_model,
                    outputs=lora_a_model,
                    show_progress=False,
                )
                lora_b_model.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_lora_models(path)),
                    inputs=lora_b_model,
                    outputs=lora_b_model,
                    show_progress=False,
                )

            with gr.Row():
                ratio_a = gr.Slider(
                    label="Model A merge ratio (eg: 0.5 mean 50%, negative subtracts)",
                    minimum=-2,
                    maximum=2,
                    step=0.01,
                    value=0.0,
                    interactive=True,
                )

                ratio_b = gr.Slider(
                    label="Model B merge ratio (eg: 0.5 mean 50%, negative subtracts)",
                    minimum=-2,
                    maximum=2,
                    step=0.01,
                    value=0.0,
                    interactive=True,
                )

            with gr.Group(), gr.Row():
                lora_c_model = gr.Dropdown(
                    label='LoRA model "C" (path to the LoRA C model)',
                    interactive=True,
                    choices=[""] + list_lora_models(current_lora_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    lora_c_model,
                    lambda: None,
                    lambda: {"choices": list_lora_models(current_lora_model_dir)},
                    "open_folder_small",
                )
                button_lora_c_model_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_lora_c_model_file.click(
                    get_file_path,
                    inputs=[lora_c_model, lora_ext, lora_ext_name],
                    outputs=lora_c_model,
                    show_progress=False,
                )

                lora_d_model = gr.Dropdown(
                    label='LoRA model "D" (path to the LoRA D model)',
                    interactive=True,
                    choices=[""] + list_lora_models(current_lora_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    lora_d_model,
                    lambda: None,
                    lambda: {"choices": list_lora_models(current_lora_model_dir)},
                    "open_folder_small",
                )
                button_lora_d_model_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_lora_d_model_file.click(
                    get_file_path,
                    inputs=[lora_d_model, lora_ext, lora_ext_name],
                    outputs=lora_d_model,
                    show_progress=False,
                )
                lora_c_model.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_lora_models(path)),
                    inputs=lora_c_model,
                    outputs=lora_c_model,
                    show_progress=False,
                )
                lora_d_model.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_lora_models(path)),
                    inputs=lora_d_model,
                    outputs=lora_d_model,
                    show_progress=False,
                )

            with gr.Row():
                ratio_c = gr.Slider(
                    label="Model C merge ratio (eg: 0.5 mean 50%, negative subtracts)",
                    minimum=-2,
                    maximum=2,
                    step=0.01,
                    value=0.0,
                    interactive=True,
                )

                ratio_d = gr.Slider(
                    label="Model D merge ratio (eg: 0.5 mean 50%, negative subtracts)",
                    minimum=-2,
                    maximum=2,
                    step=0.01,
                    value=0.0,
                    interactive=True,
                )

            with gr.Group(), gr.Row():
                save_to = gr.Dropdown(
                    label="Save to (path for the file to save...)",
                    interactive=True,
                    choices=[""] + list_save_to(current_save_dir),
                    value="",
                    allow_custom_value=True,
                )
                create_refresh_button(
                    save_to,
                    lambda: None,
                    lambda: {"choices": list_save_to(current_save_dir)},
                    "open_folder_small",
                )
                button_save_to = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_save_to.click(
                    get_saveasfilename_path,
                    inputs=[save_to, lora_ext, lora_ext_name],
                    outputs=save_to,
                    show_progress=False,
                )
                precision = gr.Radio(
                    label="Merge precision",
                    choices=["float", "fp16", "bf16"],
                    value="float",
                    interactive=True,
                )
                save_precision = gr.Radio(
                    label="Save precision",
                    choices=["float", "fp16", "bf16", "fp8"],
                    value="fp16",
                    interactive=True,
                )

                save_to.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_save_to(path)),
                    inputs=save_to,
                    outputs=save_to,
                    show_progress=False,
                )

            with gr.Group(), gr.Row():
                clip_l = gr.Dropdown(
                    label="clip_l model (Optional. Merge the text encoder LoRA into it)",
                    interactive=True,
                    choices=[""] + list_flux_models(current_flux_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                clip_l_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                clip_l_file.click(
                    get_file_path,
                    inputs=[clip_l, flux_ext, flux_ext_name],
                    outputs=clip_l,
                    show_progress=False,
                )
                clip_l.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_flux_models(path)),
                    inputs=clip_l,
                    outputs=clip_l,
                    show_progress=False,
                )
                clip_l_save_to = gr.Dropdown(
                    label="Save clip_l to (required with a clip_l model)",
                    interactive=True,
                    choices=[""] + list_save_to(current_save_dir),
                    value="",
                    allow_custom_value=True,
                )
                button_clip_l_save_to = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_clip_l_save_to.click(
                    get_saveasfilename_path,
                    inputs=[clip_l_save_to, lora_ext, lora_ext_name],
                    outputs=clip_l_save_to,
                    show_progress=False,
                )

                clip_l_save_to.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_save_to(path)),
                    inputs=clip_l_save_to,
                    outputs=clip_l_save_to,
                    show_progress=False,
                )

            with gr.Group(), gr.Row():
                t5xxl = gr.Dropdown(
                    label="t5xxl model (Optional. Merge the text encoder LoRA into it)",
                    interactive=True,
                    choices=[""] + list_flux_models(current_flux_model_dir),
                    value="",
                    allow_custom_value=True,
                )
                t5xxl_file = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                t5xxl_file.click(
                    get_file_path,
                    inputs=[t5xxl, flux_ext, flux_ext_name],
                    outputs=t5xxl,
                    show_progress=False,
                )
                t5xxl.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_flux_models(path)),
                    inputs=t5xxl,
                    outputs=t5xxl,
                    show_progress=False,
                )
                t5xxl_save_to = gr.Dropdown(
                    label="Save t5xxl to (required with a t5xxl model)",
                    interactive=True,
                    choices=[""] + list_save_to(current_save_dir),
                    value="",
                    allow_custom_value=True,
                )
                button_t5xxl_save_to = gr.Button(
                    folder_symbol,
                    elem_id="open_folder_small",
                    elem_classes=["tool"],
                    visible=(not self.headless),
                )
                button_t5xxl_save_to.click(
                    get_saveasfilename_path,
                    inputs=[t5xxl_save_to, lora_ext, lora_ext_name],
                    outputs=t5xxl_save_to,
                    show_progress=False,
                )

                t5xxl_save_to.change(
                    fn=lambda path: gr.Dropdown(choices=[""] + list_save_to(path)),
                    inputs=t5xxl_save_to,
                    outputs=t5xxl_save_to,
                    show_progress=False,
                )

            with gr.Row():
                loading_device = gr.Dropdown(
                    label="Loading device",
                    choices=["cpu", "cuda"],
                    value="cpu",
                    interactive=True,
                )
                working_device = gr.Dropdown(
                    label="Working device",
                    choices=["cpu", "cuda"],
                    value="cpu",
                    interactive=True,
                )

            with gr.Row():
                concat = gr.Checkbox(label="Concat LoRA", value=False)
                shuffle = gr.Checkbox(label="Shuffle LoRA weights", value=False)
                no_metadata = gr.Checkbox(label="Don't save metadata", value=False)

            with gr.Row():
                merge_button = gr.Button("Merge model")
                runner.stop_button()

            merge_button.click(
                self.merge_flux_lora,
                inputs=[
                    flux_model,
                    lora_a_model,
                    lora_b_model,
                    lora_c_model,
                    lora_d_model,
                    ratio_a,
                    ratio_b,
                    ratio_c,
                    ratio_d,
                    save_to,
                    precision,
                    save_precision,
                    loading_device,
                    working_device,
                    concat,
                    shuffle,
                    no_metadata,
                    clip_l,
                    clip_l_save_to,
                    t5xxl,
                    t5xxl_save_to,
                ],
                show_progress=False,
            )

    def merge_flux_lora(
        self,
        flux_model,
        lora_a_model,
        lora_b_model,
        lora_c_model,
        lora_d_model,
        ratio_a,
        ratio_b,
        ratio_c,
        ratio_d,
        save_to,
        precision,
        save_precision,
        loading_device,
        working_device,
        concat,
        shuffle,
        no_metadata,
        clip_l="",
        clip_l_save_to="",
        t5xxl="",
        t5xxl_save_to="",
    ):
        log.info("Merge FLUX LoRA...")
        models = [
            lora_a_model,
            lora_b_model,
            lora_c_model,
            lora_d_model,
        ]
        lora_models = [model for model in models if model]
        ratios = [
            ratio
            for model, ratio in zip(models, [ratio_a, ratio_b, ratio_c, ratio_d])
            if model
        ]

        # if not verify_conditions(flux_model, lora_models):
        #     log.info(
        #         "Warning: Either provide at least one LoRA model along with the FLUX model or at least two LoRA models if no FLUX model is provided."
        #     )
        #     return

        for model in [flux_model, clip_l, t5xxl] + lora_models:
            if not check_model(model):
                return

        try:
            diffusers = needs_diffusers_flag(flux_model, lora_models)
        except ValueError as e:
            log.error(f"Not merging: {e}.")
            return

        error = text_encoder_error(
            diffusers, clip_l, clip_l_save_to, t5xxl, t5xxl_save_to
        )
        if error:
            log.error(f"Not merging: {error}.")
            return

        warn_zero_ratio_loras(models, [ratio_a, ratio_b, ratio_c, ratio_d])

        run_cmd = [rf"{PYTHON}", rf"{scriptdir}/sd-scripts/networks/flux_merge_lora.py"]

        if flux_model:
            run_cmd.extend(["--flux_model", rf"{flux_model}"])

        run_cmd.extend(
            [
                "--save_precision",
                save_precision,
                "--precision",
                precision,
                "--save_to",
                rf"{save_to}",
                "--loading_device",
                loading_device,
                "--working_device",
                working_device,
            ]
        )

        if lora_models:
            run_cmd.append("--models")
            run_cmd.extend(lora_models)
            run_cmd.append("--ratios")
            run_cmd.extend(map(str, ratios))

        if concat:
            run_cmd.append("--concat")
        if shuffle:
            run_cmd.append("--shuffle")
        if no_metadata:
            run_cmd.append("--no_metadata")
        for flag, value in (
            ("--clip_l", clip_l),
            ("--clip_l_save_to", clip_l_save_to),
            ("--t5xxl", t5xxl),
            ("--t5xxl_save_to", t5xxl_save_to),
        ):
            if value:
                run_cmd.extend([flag, rf"{value}"])
        if diffusers:
            run_cmd.append("--diffusers")

        env = setup_environment()

        # Reconstruct the safe command string for display
        command_to_run = " ".join(run_cmd)
        log.info(f"Executing command: {command_to_run}")

        # Run the command in the sd-scripts folder context
        returncode = runner.run(run_cmd, env=env)
        runner.report(log, returncode, "merging")
