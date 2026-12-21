"""Make sample images with a trained LoRA, without training.

Runs sd-scripts' own LoRA trainer (the `*train_network.py` script given) on a
one-image stub dataset with the LoRA as `network_weights`, makes the samples
at step 0 (the "Sample at first" images), and stops before any training step
or save. The images are the ones "Sample image generation during training"
gives, for every architecture, with the form's own precision, block swap, fp8
and so on. Backs the "Make sample images" section of the v2 LoRA tab.

eg: accelerate launch tools/sample_images.py flux_train_network.py \
        --lora out/my_lora.safetensors --config_file run.toml

Everything after the script name that is not `--lora` or `--work_dir` goes to
the script's own parser, as for a training run.
"""

import argparse
import importlib
import json
import math
import os
import re
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SD_SCRIPTS = REPO_ROOT / "sd-scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SD_SCRIPTS))

from PIL import Image
from safetensors import SafetensorError, safe_open

from kohya_gui.custom_logging import setup_logging

log = setup_logging()

# The network modules the GUI can train (`_derive_network_module_and_args` in
# kohya_gui_v2/tabs/lora_derivations.py; a test keeps the two equal). A module
# named in a downloaded file is imported only when it is in this list.
NETWORK_MODULES = frozenset(
    {
        "lycoris.kohya",
        "networks.lora",
        "networks.lora_fa",
        "networks.lora_sd3",
        "networks.lora_flux",
        "networks.lora_hunyuan_image",
        "networks.lora_anima",
        "networks.lora_lumina",
        "networks.lora_generic",
        "networks.loha",
        "networks.lokr",
        "networks.dylora",
        "networks.oft_flux",
        "networks.oft_v2",
        "networks.boft",
    }
)
# Their trainers re-encode CLIP at sampling and keep only T5 cached.
T5_ONLY_CACHE_SCRIPTS = frozenset({"flux_train_network.py", "sd3_train_network.py"})
T5_PREFIX = "lora_te3"
TEXT_ENCODER_PREFIX = "lora_te"

# Only the dataset, optimizer and scheduler settings of the form are reset by
# what `library.args` adds; train_inpainting stays: it changes the model and the
# sampling, not only the data.
KEPT_DATASET_DESTS = frozenset({"train_inpainting"})
# Settings that only matter to a training run (or could fail one with a stub
# dataset). Only those the script's parser has are touched.
RESET_TO_DEFAULT = (
    "resume",
    "resume_from_huggingface",
    "initial_epoch",
    "initial_step",
    "skip_until_initial_step",
    "save_state",
    "save_state_on_train_end",
    "save_state_to_huggingface",
    "save_last_n_epochs_state",
    "save_last_n_steps_state",
    "log_with",
    "logging_dir",
    "log_prefix",
    "log_tracker_name",
    "log_tracker_config",
    "wandb_run_name",
    "wandb_api_key",
    "huggingface_repo_id",
    "huggingface_token",
    "huggingface_path_in_repo",
    "async_upload",
    "deepspeed",
    "torch_compile",
    "compile",
    "dynamo_backend",
    "gradient_checkpointing",
    "cpu_offload_checkpointing",
    "unsloth_offload_checkpointing",
    "scale_weight_norms",
    "run_control",
    "replica_devices",
    "masked_loss",
    "dataset_config",
    "show_timesteps",
    "validation_seed",
    "validation_split",
    "validate_every_n_steps",
    "validate_every_n_epochs",
    "max_validation_steps",
    "persistent_data_loader_workers",
    "network_train_text_encoder_only",
    "max_train_epochs",
)

STUB_FOLDER = "1_stub"  # the DreamBooth "<repeats>_<name>" layout
STUB_SIZE = 256


class LoraDoesNotFit(Exception):
    """The LoRA file has no weight for this model, or an unreadable one."""


class SamplingDone(Exception):
    """Raised after the samples are made: nothing else may run."""


# --- the LoRA file ---------------------------------------------------------


def read_metadata(path: str) -> dict:
    """The safetensors metadata of `path`; empty for another format, or when the
    header cannot be read."""
    if not path.lower().endswith(".safetensors"):
        return {}
    try:
        with safe_open(path, "pt") as f:
            return dict(f.metadata() or {})
    except (SafetensorError, OSError):  # not a safetensors file
        return {}


def read_keys(path: str) -> list[str]:
    """The tensor names of the LoRA file."""
    if path.lower().endswith(".safetensors"):
        with safe_open(path, "pt") as f:
            return list(f.keys())
    import torch

    return list(torch.load(path, map_location="cpu", weights_only=True))


def module_names(keys) -> set[str]:
    """The LoRA module of each key: the text before the first dot."""
    return {key.split(".")[0] for key in keys if "." in key}


def check_fit(file_names: set[str], network_names: set[str]) -> int:
    """How many modules of the file the network has no place for. Raises
    `LoraDoesNotFit` when none fit: the images would be the base model's."""
    if not file_names & network_names:
        raise LoraDoesNotFit(
            "The LoRA does not fit this model: none of its weights belong to "
            "the network the form describes. Check that the model and the "
            "architecture are the ones the LoRA was trained for."
        )
    return len(file_names - network_names)


# --- the network ------------------------------------------------------------


def _number(text) -> float | None:
    """`text` as a number; None for "None", "Dynamic" and anything else."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def network_overrides(metadata: dict) -> dict:
    """The network settings to put on the args, from the LoRA's own metadata.

    Empty for a module that is not one the GUI trains: the form's network is
    kept. `dim_from_weights` is how sd-scripts loads a LoRA for further training,
    except for LyCORIS, whose from-weights builder is wrong for LoKr (LyCORIS
    #293): it is built as trained, from the recorded dimension and alpha.
    """
    module = metadata.get("ss_network_module")
    if module not in NETWORK_MODULES:
        return {"dim_from_weights": True}
    try:
        recorded = json.loads(metadata.get("ss_network_args") or "{}")
    except ValueError:
        recorded = None
    if not isinstance(recorded, dict):
        return {"dim_from_weights": True}
    overrides = {
        "network_module": module,
        # The trainer records an unset dropout as null: "dropout=None" is no number.
        "network_args": [
            f"{key}={value}" for key, value in recorded.items() if value is not None
        ],
        "dim_from_weights": True,
    }
    if module == "lycoris.kohya":
        dim = _number(metadata.get("ss_network_dim"))
        if dim is not None and dim >= 1 and dim == int(dim):
            alpha = _number(metadata.get("ss_network_alpha"))
            overrides.update(
                dim_from_weights=False,
                network_dim=int(dim),
                network_alpha=dim if alpha is None else alpha,
            )
    return overrides


def text_encoder_overrides(keys, script: str) -> dict:
    """Train only the unet when the file has no text encoder weights. With them,
    cached text encoder outputs would ignore the LoRA, so caching goes off,
    except where the trainer re-encodes CLIP anyway and the file leaves T5 alone."""
    names = module_names(keys)
    has_text_encoder = any(name.startswith(TEXT_ENCODER_PREFIX) for name in names)
    overrides = {"network_train_unet_only": not has_text_encoder}
    has_t5 = any(name.startswith(T5_PREFIX) for name in names)
    keeps_cache = script in T5_ONLY_CACHE_SCRIPTS and not has_t5
    if has_text_encoder and not keeps_cache:
        overrides.update(
            cache_text_encoder_outputs=False, cache_text_encoder_outputs_to_disk=False
        )
    return overrides


# --- the args ---------------------------------------------------------------


def _added_dests(add, *add_args) -> list[str]:
    """The dests `add(parser, *add_args)` puts on a parser."""
    parser = argparse.ArgumentParser(add_help=False)
    add(parser, *add_args)
    return [action.dest for action in parser._actions]


def make_stub_dataset(work_dir: str) -> None:
    """One grey image with a caption: the dataset the trainer wants to see."""
    folder = os.path.join(work_dir, STUB_FOLDER)
    os.makedirs(folder, exist_ok=True)
    Image.new("RGB", (STUB_SIZE, STUB_SIZE), (128, 128, 128)).save(
        os.path.join(folder, "stub.png")
    )
    with open(os.path.join(folder, "stub.caption"), "w", encoding="utf-8") as f:
        f.write("stub")


def apply_overrides(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    script: str,
    lora: str,
    work_dir: str,
    keys,
    metadata: dict,
) -> None:
    """Turn the training args of the form into those of a one-step run that
    only samples, with `lora` loaded."""
    from library import args as library_args

    def reset(*dests):
        for dest in dests:
            if hasattr(args, dest):
                setattr(args, dest, parser.get_default(dest))

    reset(
        *(
            dest
            for dest in _added_dests(
                library_args.add_dataset_arguments, True, True, True
            )
            + _added_dests(library_args.add_optimizer_arguments)
            if dest not in KEPT_DATASET_DESTS
        ),
        *RESET_TO_DEFAULT,
    )
    overrides = {
        "optimizer_type": "AdamW",
        "lr_scheduler": "constant",
        "max_train_steps": 1,
        "train_data_dir": work_dir,
        "resolution": f"{STUB_SIZE},{STUB_SIZE}",
        # Cached latents and train_inpainting exclude each other.
        "cache_latents": not getattr(args, "train_inpainting", False),
        "max_data_loader_n_workers": 0,
        "sample_at_first": True,
        "network_weights": lora,
        "output_name": Path(lora).stem,
        **network_overrides(metadata),
        **text_encoder_overrides(keys, script),
    }
    for dest, value in overrides.items():
        if hasattr(args, dest):
            setattr(args, dest, value)
    # What the scripts that have this choice do after reading the TOML.
    if getattr(args, "attn_mode", None) == "sdpa":
        args.attn_mode = "torch"


# --- the trainer ------------------------------------------------------------


def sampling_trainer(base: type) -> type:
    """`base` (a trainer class) that checks the LoRA against its network, samples
    at step 0 and stops there. Nothing is trained or saved."""

    class SampleOnly(base):
        sampled = False

        def create_network(
            self, args, network_module, vae, text_encoder, unet, net_kwargs
        ):
            network = super().create_network(
                args, network_module, vae, text_encoder, unet, net_kwargs
            )
            if network is None:
                return None
            network.eval()  # a new network is in train mode: dropout would change the images
            load_weights = network.load_weights

            def checked_load_weights(file):
                info = load_weights(file)
                # The modules join the network in apply_to, which runs before
                # this: only now does eval() reach them.
                network.eval()
                leftover = check_fit(
                    module_names(read_keys(file)), module_names(network.state_dict())
                )
                if leftover:
                    log.warning(
                        f"{leftover} modules of the LoRA have no place in this model "
                        "and are ignored."
                    )
                return info

            network.load_weights = checked_load_weights
            return network

        def sample_images(self, *args, **kwargs):
            super().sample_images(*args, **kwargs)
            self.sampled = True
            raise SamplingDone

    SampleOnly.__name__ = f"SampleOnly{base.__name__}"
    return SampleOnly


def load_script(name: str):
    """The module of the sd-scripts `*train_network.py` called `name`."""
    if (
        not re.fullmatch(r"\w*train_network\.py", name)
        or not (SD_SCRIPTS / name).is_file()
    ):
        raise SystemExit(f"Not a LoRA training script of sd-scripts: {name}")
    return importlib.import_module(name[:-3])


def find_trainer(module):
    """The trainer class the script runs: `NetworkTrainer` for train_network.py,
    else the subclass it defines."""
    from train_network import NetworkTrainer

    if module.__name__ == "train_network":
        return NetworkTrainer
    found = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, NetworkTrainer)
        and value.__module__ == module.__name__
    ]
    if len(found) != 1:
        raise SystemExit(f"Cannot tell which trainer {module.__name__} runs.")
    return found[0]


# --- the command line -------------------------------------------------------


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0], allow_abbrev=False
    )
    parser.add_argument(
        "script", help="the sd-scripts script, e.g. flux_train_network.py"
    )
    parser.add_argument("--lora", required=True, help="the trained LoRA file")
    parser.add_argument(
        "--work_dir",
        help="a folder of its own for the stub dataset (default: a temporary one)",
    )
    return parser


def run(argv: list[str]) -> int:
    ours, rest = command_line().parse_known_args(argv)
    lora = os.path.abspath(ours.lora)
    if not os.path.isfile(lora):
        log.error(f"The LoRA file does not exist: {lora}")
        return 1
    module = load_script(ours.script)
    trainer_class = find_trainer(module)

    # read_config_from_file parses sys.argv again, so it must be the script's own.
    sys.argv = [ours.script, *rest]
    from library import args as library_args

    parser = module.setup_parser()
    args = parser.parse_args()
    library_args.verify_command_line_training_args(args)
    args = library_args.read_config_from_file(args, parser)

    from library import sampling

    work = tempfile.TemporaryDirectory() if ours.work_dir is None else nullcontext()
    with work as temporary:
        work_dir = os.path.abspath(ours.work_dir or temporary)
        make_stub_dataset(work_dir)
        apply_overrides(
            args,
            parser,
            ours.script,
            lora,
            work_dir,
            read_keys(lora),
            read_metadata(lora),
        )
        trainer = sampling_trainer(trainer_class)()
        with sampling.collect_saved_samples() as saved:
            try:
                trainer.train(args)
            except SamplingDone:
                pass
            except LoraDoesNotFit as problem:
                log.error(str(problem))
                return 1
    if not trainer.sampled:
        log.error(
            "No sample images were made: the training script stopped before "
            "sampling. The messages above say why."
        )
        return 1
    if not saved:
        log.error(
            "No sample images were made. Check that the sample prompts are not blank "
            "and do not all use 0 steps."
        )
        return 1
    for path in saved:
        log.info(f"Sample image: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
