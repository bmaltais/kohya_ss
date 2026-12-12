import gradio as gr
import json
import math
import os
import time
from datetime import datetime
from .common_gui import (
    check_if_model_exist,
    color_aug_changed,
    get_executable_path,
    max_token_length_arg,
    get_file_path,
    get_saveasfile_path,
    join_config_path,
    print_command_and_toml,
    require_writable_directory,
    describe_max_train,
    resolve_lr_warmup_steps,
    resolve_max_train_epochs,
    run_cmd_advanced_training,
    SaveConfigFile,
    scriptdir,
    train_inpainting_changed,
    try_save_training_config,
    update_my_data,
    validate_file_path,
    validate_folder_path,
    validate_model_path,
    validate_args_setting,
    validate_extra_args,
    verify_image_folder_pattern,
    setup_environment,
    write_toml_config,
)
from .class_accelerate_launch import AccelerateLaunch
from .class_configuration_file import ConfigurationFile
from .class_gui_config import KohyaSSGUIConfig
from .class_source_model import SourceModel
from .class_basic_training import BasicTraining
from .class_advanced_training import AdvancedTraining
from .class_sd3 import sd3Training
from .class_folders import Folders
from .class_command_executor import CommandExecutor
from .class_huggingface import HuggingFace
from .class_metadata import MetaData
from .class_sdxl_parameters import SDXLParameters
from .class_flux1 import flux1Training

from .dreambooth_folder_creation_gui import (
    gradio_dreambooth_folder_creation_tab,
)
from .dataset_balancing_gui import gradio_dataset_balancing_tab
from .class_sample_images import SampleImages, create_prompt_file
from .class_tensorboard import TensorboardManager

from .custom_logging import setup_logging

# Set up logging
log = setup_logging()

# Setup command executor
executor = None

# Setup huggingface
huggingface = None
train_state_value = time.time()

# Populated by the tab builder with the (param_name, component) pairs backing
# settings_list, in the same order as train_model's/save_configuration's/
# open_configuration's shared keyword-argument order. Exposed at module level
# so tests can assert it stays in sync without rebuilding the whole GUI.
last_built_field_registry = None

# Populated by the tab builder with the dict-keyed adapter callables wired to
# the train/save/load buttons (GH #3543 M3). Exposed at module level so tests
# can invoke the real .click()-bound callables directly.
last_built_gui_entries = None


def save_configuration(
    save_as_bool,
    file_path,
    pretrained_model_name_or_path,
    v2,
    v_parameterization,
    sdxl,
    flux1_checkbox,
    logging_dir,
    train_data_dir,
    reg_data_dir,
    output_dir,
    dataset_config,
    max_resolution,
    learning_rate,
    learning_rate_te,
    learning_rate_te1,
    learning_rate_te2,
    lr_scheduler,
    lr_warmup,
    lr_warmup_steps,
    train_batch_size,
    epoch,
    save_every_n_epochs,
    mixed_precision,
    save_precision,
    seed,
    num_cpu_threads_per_process,
    cache_latents,
    cache_latents_to_disk,
    train_inpainting,
    caption_extension,
    enable_bucket,
    gradient_checkpointing,
    fp8_base,
    full_fp16,
    full_bf16,
    no_token_padding,
    stop_text_encoder_training,
    min_bucket_reso,
    max_bucket_reso,
    # use_8bit_adam,
    xformers,
    save_model_as,
    shuffle_caption,
    save_state,
    save_state_on_train_end,
    resume,
    prior_loss_weight,
    color_aug,
    flip_aug,
    masked_loss,
    clip_skip,
    vae,
    dynamo_backend,
    dynamo_mode,
    dynamo_use_fullgraph,
    dynamo_use_dynamic,
    extra_accelerate_launch_args,
    num_processes,
    num_machines,
    multi_gpu,
    gpu_ids,
    main_process_port,
    output_name,
    max_token_length,
    max_train_epochs,
    max_train_steps,
    max_data_loader_n_workers,
    mem_eff_attn,
    gradient_accumulation_steps,
    model_list,
    keep_tokens,
    lr_scheduler_num_cycles,
    lr_scheduler_power,
    max_grad_norm,
    persistent_data_loader_workers,
    bucket_no_upscale,
    random_crop,
    bucket_reso_steps,
    v_pred_like_loss,
    caption_dropout_every_n_epochs,
    caption_dropout_rate,
    optimizer,
    optimizer_args,
    lr_scheduler_args,
    lr_scheduler_type,
    noise_offset_type,
    noise_offset,
    noise_offset_random_strength,
    adaptive_noise_scale,
    multires_noise_iterations,
    multires_noise_discount,
    ip_noise_gamma,
    ip_noise_gamma_random_strength,
    sample_every_n_steps,
    sample_every_n_epochs,
    sample_sampler,
    sample_prompts,
    additional_parameters,
    loss_type,
    huber_schedule,
    huber_c,
    huber_scale,
    vae_batch_size,
    min_snr_gamma,
    weighted_captions,
    save_every_n_steps,
    save_last_n_steps,
    save_last_n_steps_state,
    save_last_n_epochs,
    save_last_n_epochs_state,
    skip_cache_check,
    log_with,
    wandb_api_key,
    wandb_run_name,
    log_tracker_name,
    log_tracker_config,
    log_config,
    scale_v_pred_loss_like_noise_pred,
    disable_mmap_load_safetensors,
    fused_backward_pass,
    fused_optimizer_groups,
    sdxl_cache_text_encoder_outputs,
    sdxl_no_half_vae,
    min_timestep,
    max_timestep,
    debiased_estimation_loss,
    huggingface_repo_id,
    huggingface_token,
    huggingface_repo_type,
    huggingface_repo_visibility,
    huggingface_path_in_repo,
    save_state_to_huggingface,
    resume_from_huggingface,
    async_upload,
    metadata_author,
    metadata_description,
    metadata_license,
    metadata_tags,
    metadata_title,
    # SD3 parameters
    sd3_cache_text_encoder_outputs,
    sd3_cache_text_encoder_outputs_to_disk,
    sd3_fused_backward_pass,
    clip_g,
    clip_l,
    logit_mean,
    logit_std,
    mode_scale,
    save_clip,
    save_t5xxl,
    t5xxl,
    t5xxl_device,
    t5xxl_dtype,
    sd3_text_encoder_batch_size,
    weighting_scheme,
    sd3_checkbox,
    # Flux.1
    flux1_cache_text_encoder_outputs,
    flux1_cache_text_encoder_outputs_to_disk,
    ae,
    flux1_clip_l,
    flux1_t5xxl,
    discrete_flow_shift,
    model_prediction_type,
    timestep_sampling,
    split_mode,
    train_blocks,
    t5xxl_max_token_length,
    guidance_scale,
    blockwise_fused_optimizers,
    flux_fused_backward_pass,
    cpu_offload_checkpointing,
    blocks_to_swap,
    single_blocks_to_swap,
    double_blocks_to_swap,
    show_timesteps,
    show_timesteps_resolution,
    mem_eff_save,
    apply_t5_attn_mask,
):
    # Get list of function parameters and values
    parameters = list(locals().items())

    original_file_path = file_path

    if save_as_bool:
        log.info("Save as...")
        file_path = get_saveasfile_path(file_path)
    else:
        log.info("Save...")
        if file_path == None or file_path == "":
            file_path = get_saveasfile_path(file_path)

    if file_path == None or file_path == "":
        return original_file_path  # In case a file_path was provided and the user decide to cancel the open action

    # Extract the destination directory from the file path
    destination_directory = os.path.dirname(file_path)

    # Create the destination directory if it doesn't exist
    if not os.path.exists(destination_directory):
        os.makedirs(destination_directory)

    SaveConfigFile(
        parameters=parameters,
        file_path=file_path,
        exclusion=["file_path", "save_as"],
    )

    return file_path


def open_configuration(
    ask_for_file,
    file_path,
    pretrained_model_name_or_path,
    v2,
    v_parameterization,
    sdxl,
    flux1_checkbox,
    logging_dir,
    train_data_dir,
    reg_data_dir,
    output_dir,
    dataset_config,
    max_resolution,
    learning_rate,
    learning_rate_te,
    learning_rate_te1,
    learning_rate_te2,
    lr_scheduler,
    lr_warmup,
    lr_warmup_steps,
    train_batch_size,
    epoch,
    save_every_n_epochs,
    mixed_precision,
    save_precision,
    seed,
    num_cpu_threads_per_process,
    cache_latents,
    cache_latents_to_disk,
    train_inpainting,
    caption_extension,
    enable_bucket,
    gradient_checkpointing,
    fp8_base,
    full_fp16,
    full_bf16,
    no_token_padding,
    stop_text_encoder_training,
    min_bucket_reso,
    max_bucket_reso,
    # use_8bit_adam,
    xformers,
    save_model_as,
    shuffle_caption,
    save_state,
    save_state_on_train_end,
    resume,
    prior_loss_weight,
    color_aug,
    flip_aug,
    masked_loss,
    clip_skip,
    vae,
    dynamo_backend,
    dynamo_mode,
    dynamo_use_fullgraph,
    dynamo_use_dynamic,
    extra_accelerate_launch_args,
    num_processes,
    num_machines,
    multi_gpu,
    gpu_ids,
    main_process_port,
    output_name,
    max_token_length,
    max_train_epochs,
    max_train_steps,
    max_data_loader_n_workers,
    mem_eff_attn,
    gradient_accumulation_steps,
    model_list,
    keep_tokens,
    lr_scheduler_num_cycles,
    lr_scheduler_power,
    max_grad_norm,
    persistent_data_loader_workers,
    bucket_no_upscale,
    random_crop,
    bucket_reso_steps,
    v_pred_like_loss,
    caption_dropout_every_n_epochs,
    caption_dropout_rate,
    optimizer,
    optimizer_args,
    lr_scheduler_args,
    lr_scheduler_type,
    noise_offset_type,
    noise_offset,
    noise_offset_random_strength,
    adaptive_noise_scale,
    multires_noise_iterations,
    multires_noise_discount,
    ip_noise_gamma,
    ip_noise_gamma_random_strength,
    sample_every_n_steps,
    sample_every_n_epochs,
    sample_sampler,
    sample_prompts,
    additional_parameters,
    loss_type,
    huber_schedule,
    huber_c,
    huber_scale,
    vae_batch_size,
    min_snr_gamma,
    weighted_captions,
    save_every_n_steps,
    save_last_n_steps,
    save_last_n_steps_state,
    save_last_n_epochs,
    save_last_n_epochs_state,
    skip_cache_check,
    log_with,
    wandb_api_key,
    wandb_run_name,
    log_tracker_name,
    log_tracker_config,
    log_config,
    scale_v_pred_loss_like_noise_pred,
    disable_mmap_load_safetensors,
    fused_backward_pass,
    fused_optimizer_groups,
    sdxl_cache_text_encoder_outputs,
    sdxl_no_half_vae,
    min_timestep,
    max_timestep,
    debiased_estimation_loss,
    huggingface_repo_id,
    huggingface_token,
    huggingface_repo_type,
    huggingface_repo_visibility,
    huggingface_path_in_repo,
    save_state_to_huggingface,
    resume_from_huggingface,
    async_upload,
    metadata_author,
    metadata_description,
    metadata_license,
    metadata_tags,
    metadata_title,
    # SD3 parameters
    sd3_cache_text_encoder_outputs,
    sd3_cache_text_encoder_outputs_to_disk,
    sd3_fused_backward_pass,
    clip_g,
    clip_l,
    logit_mean,
    logit_std,
    mode_scale,
    save_clip,
    save_t5xxl,
    t5xxl,
    t5xxl_device,
    t5xxl_dtype,
    sd3_text_encoder_batch_size,
    weighting_scheme,
    sd3_checkbox,
    # Flux.1
    flux1_cache_text_encoder_outputs,
    flux1_cache_text_encoder_outputs_to_disk,
    ae,
    flux1_clip_l,
    flux1_t5xxl,
    discrete_flow_shift,
    model_prediction_type,
    timestep_sampling,
    split_mode,
    train_blocks,
    t5xxl_max_token_length,
    guidance_scale,
    blockwise_fused_optimizers,
    flux_fused_backward_pass,
    cpu_offload_checkpointing,
    blocks_to_swap,
    single_blocks_to_swap,
    double_blocks_to_swap,
    show_timesteps,
    show_timesteps_resolution,
    mem_eff_save,
    apply_t5_attn_mask,
):
    # Get list of function parameters and values
    parameters = list(locals().items())

    original_file_path = file_path

    if ask_for_file:
        file_path = get_file_path(file_path)

    if not file_path == "" and not file_path == None:
        # load variables from JSON file
        with open(file_path, "r", encoding="utf-8") as f:
            my_data = json.load(f)
            log.info("Loading config...")
            # Update values to fix deprecated use_8bit_adam checkbox and set appropriate optimizer if it is set to True
            my_data = update_my_data(my_data)
    else:
        file_path = original_file_path  # In case a file_path was provided and the user decide to cancel the open action
        my_data = {}

    values = [file_path]
    for key, value in parameters:
        # Set the value in the dictionary to the corresponding value in `my_data`, or the default value if not found
        if not key in ["ask_for_file", "file_path"]:
            values.append(my_data.get(key, value))
    return tuple(values)


def train_model(
    headless,
    print_only,
    pretrained_model_name_or_path,
    v2,
    v_parameterization,
    sdxl,
    flux1_checkbox,
    logging_dir,
    train_data_dir,
    reg_data_dir,
    output_dir,
    dataset_config,
    max_resolution,
    learning_rate,
    learning_rate_te,
    learning_rate_te1,
    learning_rate_te2,
    lr_scheduler,
    lr_warmup,
    lr_warmup_steps,
    train_batch_size,
    epoch,
    save_every_n_epochs,
    mixed_precision,
    save_precision,
    seed,
    num_cpu_threads_per_process,
    cache_latents,
    cache_latents_to_disk,
    train_inpainting,
    caption_extension,
    enable_bucket,
    gradient_checkpointing,
    fp8_base,
    full_fp16,
    full_bf16,
    no_token_padding,
    stop_text_encoder_training,
    min_bucket_reso,
    max_bucket_reso,
    # use_8bit_adam,
    xformers,
    save_model_as,
    shuffle_caption,
    save_state,
    save_state_on_train_end,
    resume,
    prior_loss_weight,
    color_aug,
    flip_aug,
    masked_loss,
    clip_skip,
    vae,
    dynamo_backend,
    dynamo_mode,
    dynamo_use_fullgraph,
    dynamo_use_dynamic,
    extra_accelerate_launch_args,
    num_processes,
    num_machines,
    multi_gpu,
    gpu_ids,
    main_process_port,
    output_name,
    max_token_length,
    max_train_epochs,
    max_train_steps,
    max_data_loader_n_workers,
    mem_eff_attn,
    gradient_accumulation_steps,
    model_list,  # Keep this. Yes, it is unused here but required given the common list used
    keep_tokens,
    lr_scheduler_num_cycles,
    lr_scheduler_power,
    max_grad_norm,
    persistent_data_loader_workers,
    bucket_no_upscale,
    random_crop,
    bucket_reso_steps,
    v_pred_like_loss,
    caption_dropout_every_n_epochs,
    caption_dropout_rate,
    optimizer,
    optimizer_args,
    lr_scheduler_args,
    lr_scheduler_type,
    noise_offset_type,
    noise_offset,
    noise_offset_random_strength,
    adaptive_noise_scale,
    multires_noise_iterations,
    multires_noise_discount,
    ip_noise_gamma,
    ip_noise_gamma_random_strength,
    sample_every_n_steps,
    sample_every_n_epochs,
    sample_sampler,
    sample_prompts,
    additional_parameters,
    loss_type,
    huber_schedule,
    huber_c,
    huber_scale,
    vae_batch_size,
    min_snr_gamma,
    weighted_captions,
    save_every_n_steps,
    save_last_n_steps,
    save_last_n_steps_state,
    save_last_n_epochs,
    save_last_n_epochs_state,
    skip_cache_check,
    log_with,
    wandb_api_key,
    wandb_run_name,
    log_tracker_name,
    log_tracker_config,
    log_config,
    scale_v_pred_loss_like_noise_pred,
    disable_mmap_load_safetensors,
    fused_backward_pass,
    fused_optimizer_groups,
    sdxl_cache_text_encoder_outputs,
    sdxl_no_half_vae,
    min_timestep,
    max_timestep,
    debiased_estimation_loss,
    huggingface_repo_id,
    huggingface_token,
    huggingface_repo_type,
    huggingface_repo_visibility,
    huggingface_path_in_repo,
    save_state_to_huggingface,
    resume_from_huggingface,
    async_upload,
    metadata_author,
    metadata_description,
    metadata_license,
    metadata_tags,
    metadata_title,
    # SD3 parameters
    sd3_cache_text_encoder_outputs,
    sd3_cache_text_encoder_outputs_to_disk,
    sd3_fused_backward_pass,
    clip_g,
    clip_l,
    logit_mean,
    logit_std,
    mode_scale,
    save_clip,
    save_t5xxl,
    t5xxl,
    t5xxl_device,
    t5xxl_dtype,
    sd3_text_encoder_batch_size,
    weighting_scheme,
    sd3_checkbox,
    # Flux.1
    flux1_cache_text_encoder_outputs,
    flux1_cache_text_encoder_outputs_to_disk,
    ae,
    flux1_clip_l,
    flux1_t5xxl,
    discrete_flow_shift,
    model_prediction_type,
    timestep_sampling,
    split_mode,
    train_blocks,
    t5xxl_max_token_length,
    guidance_scale,
    blockwise_fused_optimizers,
    flux_fused_backward_pass,
    cpu_offload_checkpointing,
    blocks_to_swap,
    single_blocks_to_swap,
    double_blocks_to_swap,
    show_timesteps,
    show_timesteps_resolution,
    mem_eff_save,
    apply_t5_attn_mask,
):
    # Get list of function parameters and values
    parameters = list(locals().items())
    global train_state_value

    TRAIN_BUTTON_VISIBLE = [
        gr.Button(visible=True),
        gr.Button(visible=False or headless),
        gr.Textbox(value=train_state_value),
    ]

    if executor.is_running():
        log.error("Training is already running. Can't start another training session.")
        return TRAIN_BUTTON_VISIBLE

    log.info("Start training Dreambooth...")

    log.info("Validating lr scheduler arguments...")
    if not validate_args_setting(lr_scheduler_args):
        return TRAIN_BUTTON_VISIBLE

    log.info("Validating optimizer arguments...")
    if not validate_args_setting(optimizer_args):
        return TRAIN_BUTTON_VISIBLE

    if not validate_extra_args(
        {
            "Additional parameters": additional_parameters,
            "Extra accelerate launch arguments": extra_accelerate_launch_args,
        },
        headless,
    ):
        return TRAIN_BUTTON_VISIBLE

    #
    # Validate paths
    #

    if not validate_file_path(dataset_config):
        return TRAIN_BUTTON_VISIBLE

    if not validate_file_path(log_tracker_config):
        return TRAIN_BUTTON_VISIBLE

    if not validate_folder_path(
        logging_dir, can_be_written_to=True, create_if_not_exists=True
    ):
        return TRAIN_BUTTON_VISIBLE

    if not require_writable_directory(output_dir, headless=headless):
        return TRAIN_BUTTON_VISIBLE

    if not validate_model_path(pretrained_model_name_or_path):
        return TRAIN_BUTTON_VISIBLE

    if not validate_folder_path(reg_data_dir):
        return TRAIN_BUTTON_VISIBLE

    if not validate_folder_path(resume):
        return TRAIN_BUTTON_VISIBLE

    if not validate_folder_path(train_data_dir):
        return TRAIN_BUTTON_VISIBLE

    if not validate_model_path(vae):
        return TRAIN_BUTTON_VISIBLE

    # DreamBooth-style layout: train_data_dir must be parent of N_name folders.
    # Skip when a dataset TOML defines the layout instead (GH #3374).
    if not dataset_config:
        if not verify_image_folder_pattern(
            train_data_dir, headless=headless, label="Image folder"
        ):
            return TRAIN_BUTTON_VISIBLE
        if not verify_image_folder_pattern(
            reg_data_dir, headless=headless, label="Regularisation folder"
        ):
            return TRAIN_BUTTON_VISIBLE

    #
    # End of path validation
    #

    if not print_only and check_if_model_exist(
        output_name, output_dir, save_model_as, headless=headless
    ):
        return TRAIN_BUTTON_VISIBLE

    if dataset_config:
        log.info(
            "Dataset config toml file used, skipping total_steps, train_batch_size, gradient_accumulation_steps, epoch, reg_factor, max_train_steps calculations..."
        )

        if max_train_steps == 0:
            max_train_steps_info = "Max train steps: 0. sd-scripts will therefore default to 1600. Please specify a different value if required."
        else:
            max_train_steps_info = f"Max train steps: {max_train_steps}"
    else:
        if train_data_dir == "":
            log.error("Train data dir is empty")
            return TRAIN_BUTTON_VISIBLE

        # Get a list of all subfolders in train_data_dir
        subfolders = [
            f
            for f in os.listdir(train_data_dir)
            if os.path.isdir(os.path.join(train_data_dir, f))
        ]

        total_steps = 0

        # Loop through each subfolder and extract the number of repeats
        for folder in subfolders:
            try:
                # Extract the number of repeats from the folder name
                repeats = int(folder.split("_")[0])
                log.info(f"Folder {folder}: {repeats} repeats found")

                # Count the number of images in the folder
                num_images = len(
                    [
                        f
                        for f, lower_f in (
                            (file, file.lower())
                            for file in os.listdir(os.path.join(train_data_dir, folder))
                        )
                        if lower_f.endswith((".jpg", ".jpeg", ".png", ".webp"))
                    ]
                )

                log.info(f"Folder {folder}: {num_images} images found")

                # Calculate the total number of steps for this folder
                steps = repeats * num_images

                # log.info the result
                log.info(f"Folder {folder}: {num_images} * {repeats} = {steps} steps")

                total_steps += steps

            except ValueError:
                # Handle the case where the folder name does not contain an underscore
                log.info(
                    f"Error: '{folder}' does not contain an underscore, skipping..."
                )

        if reg_data_dir == "":
            reg_factor = 1
        else:
            log.warning(
                "Regularization images are used... Will double the number of steps required..."
            )
            reg_factor = 2

        log.info(f"Regularization factor: {reg_factor}")

        if max_train_steps == 0 and stop_text_encoder_training > 0:
            # train_db.py counts stop_text_encoder_training in absolute steps, so
            # the percent needs a step count. This estimate ignores bucketing: it
            # is the only case where the GUI still computes max_train_steps.
            max_train_steps = int(
                math.ceil(
                    float(total_steps)
                    / int(train_batch_size)
                    / int(gradient_accumulation_steps)
                    * int(epoch)
                    * int(reg_factor)
                )
            )
            max_train_steps_info = f"max_train_steps ({total_steps} / {train_batch_size} / {gradient_accumulation_steps} * {epoch} * {reg_factor}) = {max_train_steps} (estimate for Stop TE, ignores bucketing)"
        else:
            max_train_epochs = resolve_max_train_epochs(
                max_train_steps, max_train_epochs, epoch
            )
            max_train_steps_info = describe_max_train(max_train_steps, max_train_epochs)

        log.info(f"Total steps: {total_steps}")

    # Stop TE is a percent of the total steps in the GUI, an absolute step in train_db.py
    if stop_text_encoder_training > 0 and max_train_steps > 0:
        stop_text_encoder_training = math.ceil(
            float(max_train_steps) / 100 * int(stop_text_encoder_training)
        )

    # Calculate lr_warmup_steps (coerce str/None from Gradio/config — GH #3455)
    lr_warmup_steps = resolve_lr_warmup_steps(lr_warmup, lr_warmup_steps)

    log.info(f"Train batch size: {train_batch_size}")
    log.info(f"Gradient accumulation steps: {gradient_accumulation_steps}")
    log.info(f"Epoch: {epoch}")
    log.info(max_train_steps_info)
    log.info(f"lr_warmup_steps = {lr_warmup_steps}")

    accelerate_path = get_executable_path("accelerate")
    if accelerate_path == "":
        log.error("accelerate not found")
        return TRAIN_BUTTON_VISIBLE

    run_cmd = [rf"{accelerate_path}", "launch"]

    run_cmd = AccelerateLaunch.run_cmd(
        run_cmd=run_cmd,
        dynamo_backend=dynamo_backend,
        dynamo_mode=dynamo_mode,
        dynamo_use_fullgraph=dynamo_use_fullgraph,
        dynamo_use_dynamic=dynamo_use_dynamic,
        num_processes=num_processes,
        num_machines=num_machines,
        multi_gpu=multi_gpu,
        gpu_ids=gpu_ids,
        main_process_port=main_process_port,
        num_cpu_threads_per_process=num_cpu_threads_per_process,
        mixed_precision=mixed_precision,
        extra_accelerate_launch_args=extra_accelerate_launch_args,
    )

    if sdxl:
        run_cmd.append(rf"{scriptdir}/sd-scripts/sdxl_train.py")
    elif sd3_checkbox:
        run_cmd.append(rf"{scriptdir}/sd-scripts/sd3_train.py")
    elif flux1_checkbox:
        run_cmd.append(rf"{scriptdir}/sd-scripts/flux_train.py")
    else:
        run_cmd.append(rf"{scriptdir}/sd-scripts/train_db.py")

    cache_text_encoder_outputs = (
        (sdxl and sdxl_cache_text_encoder_outputs)
        or (sd3_checkbox and sd3_cache_text_encoder_outputs)
        or (flux1_checkbox and flux1_cache_text_encoder_outputs)
    )
    cache_text_encoder_outputs_to_disk = (
        sd3_checkbox and sd3_cache_text_encoder_outputs_to_disk
    ) or (flux1_checkbox and flux1_cache_text_encoder_outputs_to_disk)
    no_half_vae = sdxl and sdxl_no_half_vae
    # --train_inpainting is only supported by train_db.py/sdxl_train.py
    train_inpainting = train_inpainting and not (sd3_checkbox or flux1_checkbox)
    if train_inpainting:
        # Masks are generated randomly per training step from the source
        # image, so latent caching cannot be used at the same time.
        cache_latents = False
        cache_latents_to_disk = False
    # `parameters` was snapshotted from locals() before the overrides above;
    # keep the saved JSON training config in sync with the corrected values.
    parameters = [
        (name, value)
        for name, value in parameters
        if name not in ("train_inpainting", "cache_latents", "cache_latents_to_disk")
    ] + [
        ("train_inpainting", train_inpainting),
        ("cache_latents", cache_latents),
        ("cache_latents_to_disk", cache_latents_to_disk),
    ]
    if max_data_loader_n_workers in ("", None):
        max_data_loader_n_workers = 0
    else:
        max_data_loader_n_workers = int(max_data_loader_n_workers)

    if max_train_steps in ("", None):
        max_train_steps = 0
    else:
        max_train_steps = int(max_train_steps)

    if sdxl:
        train_text_encoder = (learning_rate_te1 != None and learning_rate_te1 > 0) or (
            learning_rate_te2 != None and learning_rate_te2 > 0
        )

    fused_backward_pass_value = False
    if sd3_checkbox:
        fused_backward_pass_value = sd3_fused_backward_pass
    elif flux1_checkbox:
        fused_backward_pass_value = flux_fused_backward_pass
    else:
        fused_backward_pass_value = fused_backward_pass

    # def save_huggingface_to_toml(self, toml_file_path: str):
    config_toml_data = {
        # Update the values in the TOML data
        "adaptive_noise_scale": (
            adaptive_noise_scale if adaptive_noise_scale != 0 else None
        ),
        "async_upload": async_upload,
        "bucket_no_upscale": bucket_no_upscale,
        "bucket_reso_steps": int(bucket_reso_steps),
        "cache_latents": cache_latents,
        "cache_latents_to_disk": cache_latents_to_disk,
        "cache_text_encoder_outputs": cache_text_encoder_outputs,
        "cache_text_encoder_outputs_to_disk": cache_text_encoder_outputs_to_disk,
        "caption_dropout_every_n_epochs": int(caption_dropout_every_n_epochs),
        "caption_dropout_rate": caption_dropout_rate,
        "caption_extension": caption_extension,
        "clip_l": flux1_clip_l if flux1_checkbox else clip_l if sd3_checkbox else None,
        "clip_skip": clip_skip if clip_skip != 0 else None,
        "color_aug": color_aug,
        "dataset_config": dataset_config,
        "debiased_estimation_loss": debiased_estimation_loss,
        "disable_mmap_load_safetensors": disable_mmap_load_safetensors,
        "dynamo_backend": dynamo_backend if dynamo_backend != "no" else None,
        "enable_bucket": enable_bucket,
        "flip_aug": flip_aug,
        "fp8_base": fp8_base,
        "full_bf16": full_bf16,
        "full_fp16": full_fp16,
        "fused_backward_pass": fused_backward_pass_value,
        "fused_optimizer_groups": (
            int(fused_optimizer_groups) if fused_optimizer_groups > 0 else None
        ),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "gradient_checkpointing": gradient_checkpointing,
        "huber_c": huber_c,
        "huber_scale": huber_scale,
        "huber_schedule": huber_schedule,
        "huggingface_path_in_repo": huggingface_path_in_repo,
        "huggingface_repo_id": huggingface_repo_id,
        "huggingface_repo_type": huggingface_repo_type,
        "huggingface_repo_visibility": huggingface_repo_visibility,
        "huggingface_token": huggingface_token,
        "ip_noise_gamma": ip_noise_gamma if ip_noise_gamma != 0 else None,
        "ip_noise_gamma_random_strength": ip_noise_gamma_random_strength,
        "keep_tokens": int(keep_tokens),
        "learning_rate": learning_rate,  # both for sd1.5 and sdxl
        # only train_db.py has learning_rate_te; sdxl has te1/te2, flux_train has none
        "learning_rate_te": (
            learning_rate_te if not (sdxl or sd3_checkbox or flux1_checkbox) else None
        ),
        "learning_rate_te1": learning_rate_te1 if sdxl else None,  # only for sdxl
        "learning_rate_te2": learning_rate_te2 if sdxl else None,  # only for sdxl
        "logging_dir": logging_dir,
        "log_config": log_config,
        "log_tracker_config": log_tracker_config,
        "log_tracker_name": log_tracker_name,
        "log_with": log_with,
        "loss_type": loss_type,
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_args": str(lr_scheduler_args).replace('"', "").split(),
        "lr_scheduler_num_cycles": (
            int(lr_scheduler_num_cycles)
            if lr_scheduler_num_cycles != ""
            else int(epoch)
        ),
        "lr_scheduler_power": lr_scheduler_power,
        "lr_scheduler_type": lr_scheduler_type if lr_scheduler_type != "" else None,
        "lr_warmup_steps": lr_warmup_steps,
        "masked_loss": masked_loss,
        "max_bucket_reso": max_bucket_reso,
        "max_grad_norm": max_grad_norm,
        "max_timestep": max_timestep if max_timestep != 0 else None,
        "max_token_length": max_token_length_arg(max_token_length),
        "max_train_epochs": (
            int(max_train_epochs) if int(max_train_epochs) != 0 else None
        ),
        "max_train_steps": int(max_train_steps) if int(max_train_steps) != 0 else None,
        "mem_eff_attn": mem_eff_attn,
        "metadata_author": metadata_author,
        "metadata_description": metadata_description,
        "metadata_license": metadata_license,
        "metadata_tags": metadata_tags,
        "metadata_title": metadata_title,
        "min_bucket_reso": int(min_bucket_reso),
        "min_snr_gamma": min_snr_gamma if min_snr_gamma != 0 else None,
        "min_timestep": min_timestep if min_timestep != 0 else None,
        "mixed_precision": mixed_precision,
        "multires_noise_discount": multires_noise_discount,
        "multires_noise_iterations": (
            multires_noise_iterations if multires_noise_iterations != 0 else None
        ),
        "no_half_vae": no_half_vae,
        "no_token_padding": no_token_padding,
        "noise_offset": noise_offset if noise_offset != 0 else None,
        "noise_offset_random_strength": noise_offset_random_strength,
        "optimizer_args": (
            str(optimizer_args).replace('"', "").split()
            if optimizer_args != ""
            else None
        ),
        "optimizer_type": optimizer,
        "output_dir": output_dir,
        "output_name": output_name,
        "persistent_data_loader_workers": bool(persistent_data_loader_workers),
        "pretrained_model_name_or_path": pretrained_model_name_or_path,
        # sdxl_train.py never applies the per-image loss weight. sd3_train.py and
        # flux_train.py do, and read prior_loss_weight from the TOML through the
        # dataset config although they declare no such option.
        "prior_loss_weight": prior_loss_weight if not sdxl else None,
        "random_crop": random_crop,
        "reg_data_dir": reg_data_dir,
        "resolution": max_resolution,
        "resume": resume,
        "resume_from_huggingface": resume_from_huggingface,
        "sample_every_n_epochs": (
            sample_every_n_epochs if sample_every_n_epochs != 0 else None
        ),
        "sample_every_n_steps": (
            sample_every_n_steps if sample_every_n_steps != 0 else None
        ),
        "sample_prompts": create_prompt_file(sample_prompts, output_dir),
        "sample_sampler": sample_sampler,
        "save_every_n_epochs": (
            save_every_n_epochs if save_every_n_epochs != 0 else None
        ),
        "save_every_n_steps": save_every_n_steps if save_every_n_steps != 0 else None,
        "save_last_n_steps": save_last_n_steps if save_last_n_steps != 0 else None,
        "save_last_n_steps_state": (
            save_last_n_steps_state if save_last_n_steps_state != 0 else None
        ),
        "save_last_n_epochs": save_last_n_epochs if save_last_n_epochs != 0 else None,
        "save_last_n_epochs_state": (
            save_last_n_epochs_state if save_last_n_epochs_state != 0 else None
        ),
        "save_model_as": save_model_as,
        "save_precision": save_precision,
        "save_state": save_state,
        "save_state_on_train_end": save_state_on_train_end,
        "save_state_to_huggingface": save_state_to_huggingface,
        "scale_v_pred_loss_like_noise_pred": scale_v_pred_loss_like_noise_pred,
        "sdpa": True if xformers == "sdpa" else None,
        "seed": int(seed) if int(seed) != 0 else None,
        "shuffle_caption": shuffle_caption,
        "skip_cache_check": skip_cache_check,
        "stop_text_encoder_training": (
            stop_text_encoder_training if stop_text_encoder_training != 0 else None
        ),
        "t5xxl": t5xxl if sd3_checkbox else flux1_t5xxl if flux1_checkbox else None,
        "train_batch_size": train_batch_size,
        "train_data_dir": train_data_dir,
        "train_inpainting": train_inpainting,
        "train_text_encoder": train_text_encoder if sdxl else None,
        "v2": v2,
        "v_parameterization": v_parameterization,
        "v_pred_like_loss": v_pred_like_loss if v_pred_like_loss != 0 else None,
        "vae": vae,
        "vae_batch_size": vae_batch_size if vae_batch_size != 0 else None,
        "wandb_api_key": wandb_api_key,
        "wandb_run_name": wandb_run_name if wandb_run_name != "" else output_name,
        "weighted_captions": weighted_captions,
        "xformers": True if xformers == "xformers" else None,
        # SD3 only Parameters
        # "cache_text_encoder_outputs": see previous assignment above for code
        # "cache_text_encoder_outputs_to_disk": see previous assignment above for code
        "clip_g": clip_g if sd3_checkbox else None,
        # "clip_l": see previous assignment above for code
        "logit_mean": logit_mean if sd3_checkbox else None,
        "logit_std": logit_std if sd3_checkbox else None,
        "mode_scale": mode_scale if sd3_checkbox else None,
        "save_clip": save_clip if sd3_checkbox else None,
        "save_t5xxl": save_t5xxl if sd3_checkbox else None,
        # "t5xxl": see previous assignment above for code
        "t5xxl_device": t5xxl_device if sd3_checkbox else None,
        "t5xxl_dtype": t5xxl_dtype if sd3_checkbox else None,
        "text_encoder_batch_size": (
            sd3_text_encoder_batch_size if sd3_checkbox else None
        ),
        "weighting_scheme": weighting_scheme if sd3_checkbox else None,
        # Flux.1 specific parameters
        # "cache_text_encoder_outputs": see previous assignment above for code
        # "cache_text_encoder_outputs_to_disk": see previous assignment above for code
        "ae": ae if flux1_checkbox else None,
        # "clip_l": see previous assignment above for code
        # "t5xxl": see previous assignment above for code
        "discrete_flow_shift": discrete_flow_shift if flux1_checkbox else None,
        "model_prediction_type": model_prediction_type if flux1_checkbox else None,
        "timestep_sampling": timestep_sampling if flux1_checkbox else None,
        # split_mode/train_blocks are LoRA-only (flux_train_network.py); this
        # tab only ever targets flux_train.py, which does not accept them.
        "split_mode": None,
        "train_blocks": None,
        "t5xxl_max_token_length": t5xxl_max_token_length if flux1_checkbox else None,
        "guidance_scale": guidance_scale if flux1_checkbox else None,
        "blockwise_fused_optimizers": (
            blockwise_fused_optimizers if flux1_checkbox else None
        ),
        # "flux_fused_backward_pass": see previous assignment of fused_backward_pass in above code
        "cpu_offload_checkpointing": (
            cpu_offload_checkpointing if flux1_checkbox else None
        ),
        "blocks_to_swap": blocks_to_swap if flux1_checkbox or sd3_checkbox else None,
        "single_blocks_to_swap": single_blocks_to_swap if flux1_checkbox else None,
        "double_blocks_to_swap": double_blocks_to_swap if flux1_checkbox else None,
        "show_timesteps": (
            show_timesteps
            if (flux1_checkbox or sd3_checkbox) and show_timesteps
            else None
        ),
        "show_timesteps_resolution": (
            show_timesteps_resolution
            if (flux1_checkbox or sd3_checkbox) and show_timesteps
            else None
        ),
        "mem_eff_save": mem_eff_save if flux1_checkbox else None,
        "apply_t5_attn_mask": apply_t5_attn_mask if flux1_checkbox else None,
    }

    # Given dictionary `config_toml_data`
    # Remove all values = "" and values = False
    config_toml_data = {
        key: value
        for key, value in config_toml_data.items()
        if not any([value == "", value is False, value is None])
    }

    config_toml_data["max_data_loader_n_workers"] = int(max_data_loader_n_workers)

    # Sort the dictionary by keys
    config_toml_data = dict(sorted(config_toml_data.items()))

    current_datetime = datetime.now()
    formatted_datetime = current_datetime.strftime("%Y%m%d-%H%M%S")
    tmpfilename = join_config_path(
        output_dir, f"config_dreambooth-{formatted_datetime}.toml"
    )

    if not write_toml_config(tmpfilename, config_toml_data, headless=headless):
        return TRAIN_BUTTON_VISIBLE

    run_cmd.append("--config_file")
    run_cmd.append(rf"{tmpfilename}")

    # Initialize a dictionary with always-included keyword arguments
    kwargs_for_training = {
        "additional_parameters": additional_parameters,
    }

    # Pass the dynamically constructed keyword arguments to the function
    run_cmd = run_cmd_advanced_training(run_cmd=run_cmd, **kwargs_for_training)

    if print_only:
        print_command_and_toml(run_cmd, tmpfilename)
    else:
        # Saving config file for model
        current_datetime = datetime.now()
        formatted_datetime = current_datetime.strftime("%Y%m%d-%H%M%S")
        file_path = join_config_path(
            output_dir, f"{output_name}_{formatted_datetime}.json"
        )

        log.info(f"Saving training config to {file_path}...")

        if not try_save_training_config(parameters, file_path, headless=headless):
            return TRAIN_BUTTON_VISIBLE

        # log.info(run_cmd)

        env = setup_environment()

        # Run the command

        executor.execute_command(run_cmd=run_cmd, env=env)

        train_state_value = time.time()

        return (
            gr.Button(visible=False or headless),
            gr.Button(visible=True),
            gr.Textbox(value=train_state_value),
        )


def dreambooth_tab(
    # train_data_dir=gr.Textbox(),
    # reg_data_dir=gr.Textbox(),
    # output_dir=gr.Textbox(),
    # logging_dir=gr.Textbox(),
    headless=False,
    config: KohyaSSGUIConfig = {},
):
    dummy_db_true = gr.Checkbox(value=True, visible=False)
    dummy_db_false = gr.Checkbox(value=False, visible=False)
    dummy_headless = gr.Checkbox(value=headless, visible=False)

    with gr.Tab("Training"), gr.Column(variant="compact"):
        gr.Markdown("Train a custom model using kohya dreambooth python code...")

        # Setup Configuration Files Gradio
        with gr.Accordion("Configuration", open=False):
            configuration = ConfigurationFile(headless=headless, config=config)

        with gr.Accordion("Accelerate launch", open=False), gr.Column():
            accelerate_launch = AccelerateLaunch(config=config)

        with gr.Column():
            source_model = SourceModel(headless=headless, config=config)

        with gr.Accordion("Folders", open=False), gr.Group():
            folders = Folders(headless=headless, config=config)

        with gr.Accordion("Metadata", open=False), gr.Group():
            metadata = MetaData(config=config)

        with gr.Accordion("Dataset Preparation", open=False):
            gr.Markdown(
                "This section provide Dreambooth tools to help setup your dataset..."
            )
            gradio_dreambooth_folder_creation_tab(
                train_data_dir_input=source_model.train_data_dir,
                reg_data_dir_input=folders.reg_data_dir,
                output_dir_input=folders.output_dir,
                logging_dir_input=folders.logging_dir,
                headless=headless,
                config=config,
            )

            gradio_dataset_balancing_tab(headless=headless)

        with gr.Accordion("Parameters", open=False), gr.Column():
            with gr.Accordion("Basic", open="True"):
                with gr.Group(elem_id="basic_tab"):
                    basic_training = BasicTraining(
                        learning_rate_value=1e-5,
                        lr_scheduler_value="cosine",
                        lr_warmup_value=10,
                        dreambooth=True,
                        sdxl_checkbox=source_model.sdxl_checkbox,
                        config=config,
                    )
                with gr.Row():
                    train_inpainting = gr.Checkbox(
                        label="Train inpainting model",
                        value=config.get("basic.train_inpainting", False),
                        info='Trains a 9-channel inpainting model with randomly generated masks. Incompatible with "Cache latents".',
                    )
                train_inpainting.change(
                    train_inpainting_changed,
                    inputs=[train_inpainting],
                    outputs=[
                        basic_training.cache_latents,
                        basic_training.cache_latents_to_disk,
                    ],
                )

            # Add SDXL Parameters
            sdxl_params = SDXLParameters(
                source_model.sdxl_checkbox,
                config=config,
                trainer="finetune",
            )

            # Add FLUX1 Parameters
            flux1_training = flux1Training(
                headless=headless,
                config=config,
                flux1_checkbox=source_model.flux1_checkbox,
                finetuning=True,
            )

            # Add SD3 Parameters
            sd3_training = sd3Training(
                headless=headless, config=config, sd3_checkbox=source_model.sd3_checkbox
            )

            with gr.Accordion("Advanced", open=False, elem_id="advanced_tab"):
                advanced_training = AdvancedTraining(headless=headless, config=config)
                advanced_training.color_aug.change(
                    color_aug_changed,
                    inputs=[advanced_training.color_aug],
                    outputs=[basic_training.cache_latents],
                )

            with gr.Accordion("Samples", open=False, elem_id="samples_tab"):
                sample = SampleImages(config=config)

            global huggingface
            with gr.Accordion("HuggingFace", open=False):
                huggingface = HuggingFace(config=config)

        global executor
        executor = CommandExecutor(headless=headless)

        with gr.Column(), gr.Group():
            with gr.Row():
                button_print = gr.Button("Print training command")

        # Setup gradio tensorboard buttons
        TensorboardManager(headless=headless, logging_dir=folders.logging_dir)

        FIELD_REGISTRY = [
            (
                "pretrained_model_name_or_path",
                source_model.pretrained_model_name_or_path,
            ),
            ("v2", source_model.v2),
            ("v_parameterization", source_model.v_parameterization),
            ("sdxl", source_model.sdxl_checkbox),
            ("flux1_checkbox", source_model.flux1_checkbox),
            ("logging_dir", folders.logging_dir),
            ("train_data_dir", source_model.train_data_dir),
            ("reg_data_dir", folders.reg_data_dir),
            ("output_dir", folders.output_dir),
            ("dataset_config", source_model.dataset_config),
            ("max_resolution", basic_training.max_resolution),
            ("learning_rate", basic_training.learning_rate),
            ("learning_rate_te", basic_training.learning_rate_te),
            ("learning_rate_te1", basic_training.learning_rate_te1),
            ("learning_rate_te2", basic_training.learning_rate_te2),
            ("lr_scheduler", basic_training.lr_scheduler),
            ("lr_warmup", basic_training.lr_warmup),
            ("lr_warmup_steps", basic_training.lr_warmup_steps),
            ("train_batch_size", basic_training.train_batch_size),
            ("epoch", basic_training.epoch),
            ("save_every_n_epochs", basic_training.save_every_n_epochs),
            ("mixed_precision", accelerate_launch.mixed_precision),
            ("save_precision", source_model.save_precision),
            ("seed", basic_training.seed),
            (
                "num_cpu_threads_per_process",
                accelerate_launch.num_cpu_threads_per_process,
            ),
            ("cache_latents", basic_training.cache_latents),
            ("cache_latents_to_disk", basic_training.cache_latents_to_disk),
            ("train_inpainting", train_inpainting),
            ("caption_extension", basic_training.caption_extension),
            ("enable_bucket", basic_training.enable_bucket),
            ("gradient_checkpointing", advanced_training.gradient_checkpointing),
            ("fp8_base", advanced_training.fp8_base),
            ("full_fp16", advanced_training.full_fp16),
            ("full_bf16", advanced_training.full_bf16),
            ("no_token_padding", advanced_training.no_token_padding),
            ("stop_text_encoder_training", basic_training.stop_text_encoder_training),
            ("min_bucket_reso", basic_training.min_bucket_reso),
            ("max_bucket_reso", basic_training.max_bucket_reso),
            ("xformers", advanced_training.xformers),
            ("save_model_as", source_model.save_model_as),
            ("shuffle_caption", advanced_training.shuffle_caption),
            ("save_state", advanced_training.save_state),
            ("save_state_on_train_end", advanced_training.save_state_on_train_end),
            ("resume", advanced_training.resume),
            ("prior_loss_weight", advanced_training.prior_loss_weight),
            ("color_aug", advanced_training.color_aug),
            ("flip_aug", advanced_training.flip_aug),
            ("masked_loss", advanced_training.masked_loss),
            ("clip_skip", advanced_training.clip_skip),
            ("vae", advanced_training.vae),
            ("dynamo_backend", accelerate_launch.dynamo_backend),
            ("dynamo_mode", accelerate_launch.dynamo_mode),
            ("dynamo_use_fullgraph", accelerate_launch.dynamo_use_fullgraph),
            ("dynamo_use_dynamic", accelerate_launch.dynamo_use_dynamic),
            (
                "extra_accelerate_launch_args",
                accelerate_launch.extra_accelerate_launch_args,
            ),
            ("num_processes", accelerate_launch.num_processes),
            ("num_machines", accelerate_launch.num_machines),
            ("multi_gpu", accelerate_launch.multi_gpu),
            ("gpu_ids", accelerate_launch.gpu_ids),
            ("main_process_port", accelerate_launch.main_process_port),
            ("output_name", source_model.output_name),
            ("max_token_length", advanced_training.max_token_length),
            ("max_train_epochs", basic_training.max_train_epochs),
            ("max_train_steps", basic_training.max_train_steps),
            ("max_data_loader_n_workers", advanced_training.max_data_loader_n_workers),
            ("mem_eff_attn", advanced_training.mem_eff_attn),
            (
                "gradient_accumulation_steps",
                advanced_training.gradient_accumulation_steps,
            ),
            ("model_list", source_model.model_list),
            ("keep_tokens", advanced_training.keep_tokens),
            ("lr_scheduler_num_cycles", basic_training.lr_scheduler_num_cycles),
            ("lr_scheduler_power", basic_training.lr_scheduler_power),
            ("max_grad_norm", basic_training.max_grad_norm),
            (
                "persistent_data_loader_workers",
                advanced_training.persistent_data_loader_workers,
            ),
            ("bucket_no_upscale", advanced_training.bucket_no_upscale),
            ("random_crop", advanced_training.random_crop),
            ("bucket_reso_steps", advanced_training.bucket_reso_steps),
            ("v_pred_like_loss", advanced_training.v_pred_like_loss),
            (
                "caption_dropout_every_n_epochs",
                advanced_training.caption_dropout_every_n_epochs,
            ),
            ("caption_dropout_rate", advanced_training.caption_dropout_rate),
            ("optimizer", basic_training.optimizer),
            ("optimizer_args", basic_training.optimizer_args),
            ("lr_scheduler_args", basic_training.lr_scheduler_args),
            ("lr_scheduler_type", basic_training.lr_scheduler_type),
            ("noise_offset_type", advanced_training.noise_offset_type),
            ("noise_offset", advanced_training.noise_offset),
            (
                "noise_offset_random_strength",
                advanced_training.noise_offset_random_strength,
            ),
            ("adaptive_noise_scale", advanced_training.adaptive_noise_scale),
            ("multires_noise_iterations", advanced_training.multires_noise_iterations),
            ("multires_noise_discount", advanced_training.multires_noise_discount),
            ("ip_noise_gamma", advanced_training.ip_noise_gamma),
            (
                "ip_noise_gamma_random_strength",
                advanced_training.ip_noise_gamma_random_strength,
            ),
            ("sample_every_n_steps", sample.sample_every_n_steps),
            ("sample_every_n_epochs", sample.sample_every_n_epochs),
            ("sample_sampler", sample.sample_sampler),
            ("sample_prompts", sample.sample_prompts),
            ("additional_parameters", advanced_training.additional_parameters),
            ("loss_type", advanced_training.loss_type),
            ("huber_schedule", advanced_training.huber_schedule),
            ("huber_c", advanced_training.huber_c),
            ("huber_scale", advanced_training.huber_scale),
            ("vae_batch_size", advanced_training.vae_batch_size),
            ("min_snr_gamma", advanced_training.min_snr_gamma),
            ("weighted_captions", advanced_training.weighted_captions),
            ("save_every_n_steps", advanced_training.save_every_n_steps),
            ("save_last_n_steps", advanced_training.save_last_n_steps),
            ("save_last_n_steps_state", advanced_training.save_last_n_steps_state),
            ("save_last_n_epochs", advanced_training.save_last_n_epochs),
            ("save_last_n_epochs_state", advanced_training.save_last_n_epochs_state),
            ("skip_cache_check", advanced_training.skip_cache_check),
            ("log_with", advanced_training.log_with),
            ("wandb_api_key", advanced_training.wandb_api_key),
            ("wandb_run_name", advanced_training.wandb_run_name),
            ("log_tracker_name", advanced_training.log_tracker_name),
            ("log_tracker_config", advanced_training.log_tracker_config),
            ("log_config", advanced_training.log_config),
            (
                "scale_v_pred_loss_like_noise_pred",
                advanced_training.scale_v_pred_loss_like_noise_pred,
            ),
            (
                "disable_mmap_load_safetensors",
                sdxl_params.disable_mmap_load_safetensors,
            ),
            ("fused_backward_pass", sdxl_params.fused_backward_pass),
            ("fused_optimizer_groups", sdxl_params.fused_optimizer_groups),
            (
                "sdxl_cache_text_encoder_outputs",
                sdxl_params.sdxl_cache_text_encoder_outputs,
            ),
            ("sdxl_no_half_vae", sdxl_params.sdxl_no_half_vae),
            ("min_timestep", advanced_training.min_timestep),
            ("max_timestep", advanced_training.max_timestep),
            ("debiased_estimation_loss", advanced_training.debiased_estimation_loss),
            ("huggingface_repo_id", huggingface.huggingface_repo_id),
            ("huggingface_token", huggingface.huggingface_token),
            ("huggingface_repo_type", huggingface.huggingface_repo_type),
            ("huggingface_repo_visibility", huggingface.huggingface_repo_visibility),
            ("huggingface_path_in_repo", huggingface.huggingface_path_in_repo),
            ("save_state_to_huggingface", huggingface.save_state_to_huggingface),
            ("resume_from_huggingface", huggingface.resume_from_huggingface),
            ("async_upload", huggingface.async_upload),
            ("metadata_author", metadata.metadata_author),
            ("metadata_description", metadata.metadata_description),
            ("metadata_license", metadata.metadata_license),
            ("metadata_tags", metadata.metadata_tags),
            ("metadata_title", metadata.metadata_title),
            (
                "sd3_cache_text_encoder_outputs",
                sd3_training.sd3_cache_text_encoder_outputs,
            ),
            (
                "sd3_cache_text_encoder_outputs_to_disk",
                sd3_training.sd3_cache_text_encoder_outputs_to_disk,
            ),
            ("sd3_fused_backward_pass", sd3_training.sd3_fused_backward_pass),
            ("clip_g", sd3_training.clip_g),
            ("clip_l", sd3_training.clip_l),
            ("logit_mean", sd3_training.logit_mean),
            ("logit_std", sd3_training.logit_std),
            ("mode_scale", sd3_training.mode_scale),
            ("save_clip", sd3_training.save_clip),
            ("save_t5xxl", sd3_training.save_t5xxl),
            ("t5xxl", sd3_training.t5xxl),
            ("t5xxl_device", sd3_training.t5xxl_device),
            ("t5xxl_dtype", sd3_training.t5xxl_dtype),
            ("sd3_text_encoder_batch_size", sd3_training.sd3_text_encoder_batch_size),
            ("weighting_scheme", sd3_training.weighting_scheme),
            ("sd3_checkbox", source_model.sd3_checkbox),
            (
                "flux1_cache_text_encoder_outputs",
                flux1_training.flux1_cache_text_encoder_outputs,
            ),
            (
                "flux1_cache_text_encoder_outputs_to_disk",
                flux1_training.flux1_cache_text_encoder_outputs_to_disk,
            ),
            ("ae", flux1_training.ae),
            ("flux1_clip_l", flux1_training.clip_l),
            ("flux1_t5xxl", flux1_training.t5xxl),
            ("discrete_flow_shift", flux1_training.discrete_flow_shift),
            ("model_prediction_type", flux1_training.model_prediction_type),
            ("timestep_sampling", flux1_training.timestep_sampling),
            ("split_mode", flux1_training.split_mode),
            ("train_blocks", flux1_training.train_blocks),
            ("t5xxl_max_token_length", flux1_training.t5xxl_max_token_length),
            ("guidance_scale", flux1_training.guidance_scale),
            ("blockwise_fused_optimizers", flux1_training.blockwise_fused_optimizers),
            ("flux_fused_backward_pass", flux1_training.flux_fused_backward_pass),
            ("cpu_offload_checkpointing", flux1_training.cpu_offload_checkpointing),
            ("blocks_to_swap", advanced_training.blocks_to_swap),
            ("single_blocks_to_swap", flux1_training.single_blocks_to_swap),
            ("double_blocks_to_swap", flux1_training.double_blocks_to_swap),
            ("show_timesteps", advanced_training.show_timesteps),
            ("show_timesteps_resolution", advanced_training.show_timesteps_resolution),
            ("mem_eff_save", flux1_training.mem_eff_save),
            ("apply_t5_attn_mask", flux1_training.apply_t5_attn_mask),
        ]
        settings_list = [comp for _, comp in FIELD_REGISTRY]

        global last_built_field_registry
        last_built_field_registry = FIELD_REGISTRY

        # GH #3543 M3: adapters at the Gradio boundary look up each argument by
        # component identity (via FIELD_REGISTRY) rather than by position, so a
        # field added out of order can no longer silently shift every
        # subsequent value into the wrong parameter. train_model's/
        # save_configuration's/open_configuration's own signatures and bodies
        # are untouched; only the .click() wiring below changes.
        def _kwargs_from_registry(data: dict) -> dict:
            return {name: data[comp] for name, comp in FIELD_REGISTRY}

        def _make_open_configuration_entry(ask_for_file_comp):
            def _entry(data: dict):
                output_components = [configuration.config_file_name] + settings_list
                result = open_configuration(
                    ask_for_file=data[ask_for_file_comp],
                    file_path=data[configuration.config_file_name],
                    **_kwargs_from_registry(data),
                )
                # Missing config file returns None — emit no-op updates so every
                # wired output is accounted for (partial {} is not guaranteed).
                if result is None:
                    return {comp: gr.update() for comp in output_components}
                if len(result) != len(output_components):
                    raise ValueError(
                        f"open_configuration returned {len(result)} values, "
                        f"expected {len(output_components)} "
                        f"(FIELD_REGISTRY/signature drift?)"
                    )
                return dict(zip(output_components, result))

            return _entry

        def _save_configuration_entry(data: dict):
            return save_configuration(
                save_as_bool=data[dummy_db_false],
                file_path=data[configuration.config_file_name],
                **_kwargs_from_registry(data),
            )

        def _make_train_model_entry(print_only_comp):
            def _entry(data: dict):
                return train_model(
                    headless=data[dummy_headless],
                    print_only=data[print_only_comp],
                    **_kwargs_from_registry(data),
                )

            return _entry

        open_config_entry = _make_open_configuration_entry(dummy_db_true)
        load_config_entry = _make_open_configuration_entry(dummy_db_false)
        train_model_entry = _make_train_model_entry(dummy_db_false)
        print_command_entry = _make_train_model_entry(dummy_db_true)

        global last_built_gui_entries
        last_built_gui_entries = {
            "open_configuration": open_config_entry,
            "load_configuration": load_config_entry,
            "save_configuration": _save_configuration_entry,
            "train_model": train_model_entry,
            "print_command": print_command_entry,
            "components": {
                "dummy_headless": dummy_headless,
                "dummy_db_true": dummy_db_true,
                "dummy_db_false": dummy_db_false,
                "config_file_name": configuration.config_file_name,
            },
        }

        configuration.button_open_config.click(
            open_config_entry,
            inputs={dummy_db_true, configuration.config_file_name, *settings_list},
            outputs={configuration.config_file_name, *settings_list},
            show_progress=False,
        )

        configuration.button_load_config.click(
            load_config_entry,
            inputs={dummy_db_false, configuration.config_file_name, *settings_list},
            outputs={configuration.config_file_name, *settings_list},
            show_progress=False,
        )

        configuration.button_save_config.click(
            _save_configuration_entry,
            inputs={dummy_db_false, configuration.config_file_name, *settings_list},
            outputs=[configuration.config_file_name],
            show_progress=False,
        )

        run_state = gr.Textbox(value=train_state_value, visible=False)

        run_state.change(
            fn=executor.wait_for_training_to_end,
            outputs=[executor.button_run, executor.button_stop_training],
        )

        executor.button_run.click(
            train_model_entry,
            inputs={dummy_headless, dummy_db_false, *settings_list},
            outputs=[executor.button_run, executor.button_stop_training, run_state],
            show_progress=False,
        )

        executor.button_stop_training.click(
            executor.kill_command,
            outputs=[executor.button_run, executor.button_stop_training],
        )

        button_print.click(
            print_command_entry,
            inputs={dummy_headless, dummy_db_true, *settings_list},
            show_progress=False,
        )

        return (
            source_model.train_data_dir,
            folders.reg_data_dir,
            folders.output_dir,
            folders.logging_dir,
        )
