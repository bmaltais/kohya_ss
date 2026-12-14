"""tools/sample_images.py: a LoRA's sample images without training.

The args are checked through every LoRA script's own `setup_parser()`; the
trainer is a small fake, so nothing loads a model.
"""

import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import toml
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SD_SCRIPTS = REPO_ROOT / "sd-scripts"
if str(SD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SD_SCRIPTS))

_spec = importlib.util.spec_from_file_location(
    "sample_images_tool", REPO_ROOT / "tools" / "sample_images.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

SCRIPTS = [
    "train_network.py",
    "sdxl_train_network.py",
    "flux_train_network.py",
    "sd3_train_network.py",
    "hunyuan_image_train_network.py",
    "anima_train_network.py",
    "lumina_train_network.py",
    "moss_image_train_network.py",
]
# A form with settings that would fail or matter in a one-step sampling run.
AWKWARD = {
    "log_with": "wandb",
    "wandb_api_key": "key",
    "logging_dir": "logs",
    "optimizer_type": "Prodigy",
    "optimizer_args": ["decouple=True"],
    "learning_rate": 1.0,
    "lr_scheduler": "cosine",
    "lr_warmup_steps": 100,
    "max_grad_norm": 0.5,
    "resume": "state",
    "initial_step": 10,
    "dataset_config": "dataset.toml",
    "train_data_dir": "images",
    "reg_data_dir": "reg",
    "shuffle_caption": True,
    "caption_dropout_rate": 0.1,
    "keep_tokens": 2,
    "enable_bucket": True,
    "resolution": "1024,1024",
    "cache_latents_to_disk": True,
    "color_aug": True,
    "gradient_checkpointing": True,
    "max_train_epochs": 20,
    "max_train_steps": 1000,
    "save_state": True,
    "validation_split": 0.2,
    "max_data_loader_n_workers": 8,
    "persistent_data_loader_workers": True,
    "network_train_text_encoder_only": True,
    "scale_weight_norms": 1.0,
    "torch_compile": True,
    "huggingface_repo_id": "me/repo",
    # What must stay.
    "output_dir": "out",
    "mixed_precision": "bf16",
    "sample_prompts": "prompts.txt",
    "sample_sampler": "euler",
    "sample_at_first": False,
    "blocks_to_swap": 4,
    "fp8_base": True,
    "clip_skip": 2,
    "cache_text_encoder_outputs": True,
    "cache_text_encoder_outputs_to_disk": True,
    "network_module": "networks.lora",
    "network_args": ["conv_dim=4"],
    "network_dim": 16,
}
KEPT = (
    "output_dir",
    "mixed_precision",
    "sample_prompts",
    "sample_sampler",
    "blocks_to_swap",
    "fp8_base",
    "clip_skip",
)


@pytest.fixture(scope="module")
def parsers():
    """script -> its parser, built once."""
    return {
        script: importlib.import_module(script[:-3]).setup_parser()
        for script in SCRIPTS
    }


def lora_file(tmp_path, names, metadata=None):
    path = tmp_path / "lora.safetensors"
    tensors = {f"{name}.lora_down.weight": torch.zeros(2, 2) for name in names}
    save_file(tensors, str(path), metadata=metadata)
    return str(path)


def overridden(parsers, script, tmp_path, names=("lora_unet_a",), metadata=None):
    """The args of the awkward form after the overrides, and the parser."""
    parser = parsers[script]
    args = parser.parse_args([])
    for dest, value in AWKWARD.items():
        if hasattr(args, dest):
            setattr(args, dest, value)
    lora = lora_file(tmp_path, names, metadata)
    tool.apply_overrides(
        args,
        parser,
        script,
        lora,
        str(tmp_path / "work"),
        tool.read_keys(lora),
        tool.read_metadata(lora),
    )
    return args, parser


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_script_gets_a_one_step_sampling_run(parsers, script, tmp_path):
    args, parser = overridden(parsers, script, tmp_path)
    work = str(tmp_path / "work")
    assert (args.train_data_dir, args.reg_data_dir) == (work, None)
    assert args.dataset_config is None and args.resolution == "256,256"
    assert (args.enable_bucket, args.shuffle_caption, args.caption_dropout_rate) == (
        False,
        False,
        0.0,
    )
    assert (args.keep_tokens, args.color_aug, args.cache_latents_to_disk) == (
        0,
        False,
        False,
    )
    assert args.cache_latents is True and args.sample_at_first is True
    assert (args.optimizer_type, args.lr_scheduler) == ("AdamW", "constant")
    assert args.optimizer_args == parser.get_default("optimizer_args")
    assert args.learning_rate == parser.get_default("learning_rate")
    assert args.lr_warmup_steps == parser.get_default("lr_warmup_steps")
    assert args.max_train_steps == 1 and args.max_train_epochs is None
    for dest in ("log_with", "wandb_api_key", "resume", "initial_step", "save_state"):
        assert getattr(args, dest) == parser.get_default(dest), dest
    assert (args.max_data_loader_n_workers, args.persistent_data_loader_workers) == (
        0,
        False,
    )
    assert args.gradient_checkpointing is False and args.torch_compile is False
    assert args.validation_split == 0.0 and args.scale_weight_norms is None
    assert args.network_train_text_encoder_only is False
    assert args.huggingface_repo_id is None
    for dest in KEPT:
        if hasattr(args, dest):  # the script's parser may not have it
            assert getattr(args, dest) == AWKWARD[dest], dest
    assert args.network_weights.endswith("lora.safetensors")
    assert args.output_name == "lora"


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_stub_is_a_dataset_the_script_reads(parsers, script, tmp_path):
    from library import config_util

    args, _ = overridden(parsers, script, tmp_path)
    tool.make_stub_dataset(args.train_data_dir)
    subsets = config_util.generate_dreambooth_subsets_config_by_subdirs(
        args.train_data_dir, args.reg_data_dir
    )
    assert len(subsets) == 1 and subsets[0]["num_repeats"] == 1
    assert sorted(p.name for p in (tmp_path / "work" / "1_stub").iterdir()) == [
        "stub.caption",
        "stub.png",
    ]


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_script_has_one_trainer(script):
    module = importlib.import_module(script[:-3])
    trainer = tool.find_trainer(module)
    assert trainer.__name__.endswith("Trainer") and hasattr(trainer, "sample_images")


def test_inpainting_keeps_its_flag_and_skips_the_latent_cache(parsers, tmp_path):
    parser = parsers["sdxl_train_network.py"]
    args = parser.parse_args([])
    args.train_inpainting = True
    lora = lora_file(tmp_path, ["lora_unet_a"])
    tool.apply_overrides(
        args, parser, "sdxl_train_network.py", lora, str(tmp_path), [], {}
    )
    assert args.train_inpainting is True and args.cache_latents is False


def test_attn_mode_sdpa_is_torch_as_in_the_scripts_main(parsers, tmp_path):
    args, _ = overridden(parsers, "anima_train_network.py", tmp_path)
    assert args.attn_mode in (None, "torch")
    parser = parsers["anima_train_network.py"]
    args = parser.parse_args(["--attn_mode", "sdpa"])
    tool.apply_overrides(
        args, parser, "anima_train_network.py", "x.safetensors", "w", [], {}
    )
    assert args.attn_mode == "torch"


def test_the_script_name_is_a_plain_train_network_script():
    for name in (
        "../train_network.py",
        "evil.py",
        "missing_train_network.py",
        "a/b_train_network.py",
    ):
        with pytest.raises(SystemExit):
            tool.load_script(name)


def test_our_options_are_taken_and_the_rest_keeps_its_order():
    ours, rest = tool.command_line().parse_known_args(
        [
            "flux_train_network.py",
            "--lora",
            "a.safetensors",
            "--config_file",
            "run.toml",
            "--network_args",
            "x=1",
            "y=2",
            "--work_dir",
            "w",
            "--seed",
            "-1",
            "--lo",
            "z",
        ]
    )
    assert (ours.script, ours.lora, ours.work_dir) == (
        "flux_train_network.py",
        "a.safetensors",
        "w",
    )
    assert rest == [
        "--config_file",
        "run.toml",
        "--network_args",
        "x=1",
        "y=2",
        "--seed",
        "-1",
        "--lo",
        "z",
    ]


# --- the network ----------------------------------------------------------


def test_the_network_modules_are_the_ones_the_gui_trains():
    source = (REPO_ROOT / "kohya_gui_v2" / "tabs" / "lora_derivations.py").read_text()
    trained = {
        module
        for line in source.splitlines()
        if "network_module =" in line
        for module in re.findall(r'"((?:networks|lycoris)\.[\w.]+)"', line)
    }
    assert trained == set(tool.NETWORK_MODULES)


def test_a_module_the_gui_cannot_train_is_never_chosen_by_the_file():
    meta = {"ss_network_module": "os.path", "ss_network_args": '{"a": "1"}'}
    assert tool.network_overrides(meta) == {"dim_from_weights": True}
    assert tool.network_overrides({}) == {"dim_from_weights": True}
    broken = {"ss_network_module": "networks.lora", "ss_network_args": "{nope"}
    assert tool.network_overrides(broken) == {"dim_from_weights": True}
    listed = {"ss_network_module": "networks.lora", "ss_network_args": "[1]"}
    assert tool.network_overrides(listed) == {"dim_from_weights": True}


def test_a_lora_uses_its_own_module_and_args_from_weights():
    meta = {
        "ss_network_module": "networks.lora_flux",
        "ss_network_args": json.dumps({"train_t5xxl": "False", "split_qkv": "True"}),
        "ss_network_dim": "8",
    }
    assert tool.network_overrides(meta) == {
        "network_module": "networks.lora_flux",
        "network_args": ["train_t5xxl=False", "split_qkv=True"],
        "dim_from_weights": True,
    }
    # No recorded args at all is a plain LoRA.
    assert (
        tool.network_overrides({"ss_network_module": "networks.lora"})["network_args"]
        == []
    )


@pytest.mark.parametrize(
    "dim, alpha, expected",
    [
        ("16", "8.0", (16, 8.0)),
        ("4.0", "4.0", (4, 4.0)),
        ("8", "None", (8, 8)),  # alpha not recorded: the dim, a scale of 1
        ("8", "Dynamic", (8, 8)),
    ],
)
def test_lycoris_is_built_as_trained(dim, alpha, expected):
    meta = {
        "ss_network_module": "lycoris.kohya",
        # sd-scripts records an unset dropout as null in every LoRA
        "ss_network_args": json.dumps(
            {"algo": "lokr", "factor": "8", "dropout": None}
        ),
        "ss_network_dim": dim,
        "ss_network_alpha": alpha,
    }
    got = tool.network_overrides(meta)
    assert got["dim_from_weights"] is False
    assert (got["network_dim"], got["network_alpha"]) == expected
    assert got["network_args"] == ["algo=lokr", "factor=8"]


@pytest.mark.parametrize("dim", ["None", "Dynamic", "", "0", "2.5", "nan"])
def test_lycoris_falls_back_to_the_weights_when_the_dim_does_not_parse(dim):
    meta = {"ss_network_module": "lycoris.kohya", "ss_network_dim": dim}
    got = tool.network_overrides(meta)
    assert got["dim_from_weights"] is True and "network_dim" not in got


def test_a_file_without_metadata_keeps_the_forms_network(parsers, tmp_path):
    for name in ("lora.pt", "lora.ckpt"):
        path = tmp_path / name
        torch.save({"lora_unet_a.lora_down.weight": torch.zeros(1)}, path)
        assert tool.read_metadata(str(path)) == {}
        assert tool.read_keys(str(path)) == ["lora_unet_a.lora_down.weight"]
    args, _ = overridden(parsers, "train_network.py", tmp_path)
    assert (args.network_module, args.network_args) == ("networks.lora", ["conv_dim=4"])
    assert args.dim_from_weights is True
    (tmp_path / "bad.safetensors").write_bytes(b"not a safetensors file")
    assert tool.read_metadata(str(tmp_path / "bad.safetensors")) == {}


def test_the_file_decides_the_network_in_the_args(parsers, tmp_path):
    meta = {
        "ss_network_module": "lycoris.kohya",
        "ss_network_args": json.dumps({"algo": "loha"}),
        "ss_network_dim": "4",
        "ss_network_alpha": "2",
    }
    args, _ = overridden(parsers, "train_network.py", tmp_path, metadata=meta)
    assert (args.network_module, args.network_args) == ("lycoris.kohya", ["algo=loha"])
    assert (args.dim_from_weights, args.network_dim, args.network_alpha) == (
        False,
        4,
        2.0,
    )


# --- text encoder -----------------------------------------------------------


def test_a_unet_only_lora_trains_no_text_encoder_and_keeps_the_cache(parsers, tmp_path):
    args, _ = overridden(parsers, "sdxl_train_network.py", tmp_path)
    assert args.network_train_unet_only is True
    assert args.cache_text_encoder_outputs is True
    assert args.cache_text_encoder_outputs_to_disk is True


@pytest.mark.parametrize("script", [s for s in SCRIPTS if s != "train_network.py"])
def test_text_encoder_weights_turn_the_cache_off(parsers, script, tmp_path):
    args, _ = overridden(
        parsers, script, tmp_path, ["lora_unet_a", "lora_te1_b", "lora_te3_c"]
    )
    assert args.network_train_unet_only is False
    assert args.cache_text_encoder_outputs is False
    assert args.cache_text_encoder_outputs_to_disk is False


@pytest.mark.parametrize("script", ["flux_train_network.py", "sd3_train_network.py"])
def test_flux_and_sd3_keep_t5_cached_without_t5_weights(parsers, script, tmp_path):
    args, _ = overridden(parsers, script, tmp_path, ["lora_unet_a", "lora_te1_b"])
    assert args.network_train_unet_only is False
    assert args.cache_text_encoder_outputs is True


def test_a_lora_with_only_text_encoder_weights(parsers, tmp_path):
    args, _ = overridden(
        parsers, "sdxl_train_network.py", tmp_path, ["lora_te1_b", "lora_te2_c"]
    )
    assert args.network_train_unet_only is False
    assert args.network_train_text_encoder_only is False  # unet modules may be absent
    assert args.cache_text_encoder_outputs is False


def test_a_script_without_the_cache_option_is_left_alone(parsers, tmp_path):
    args, _ = overridden(
        parsers, "train_network.py", tmp_path, ["lora_unet_a", "lora_te_b"]
    )
    assert args.network_train_unet_only is False
    assert not hasattr(args, "cache_text_encoder_outputs")


# --- the trainer ------------------------------------------------------------


class FakeNetwork(torch.nn.Module):
    """A network whose modules join it in `apply_to`, like sd-scripts' LoRA."""

    def __init__(self, names):
        super().__init__()
        self.loras = {name: torch.nn.Linear(2, 2) for name in names}
        for lora in self.loras.values():
            lora.dropout = torch.nn.Dropout(0.5)

    def apply_to(self):
        for name, lora in self.loras.items():
            self.add_module(name, lora)

    def load_weights(self, file):
        return "loaded"


class FakeTrainer:
    """Calls the hooks in train() the way NetworkTrainer.train does."""

    network_names = ("lora_unet_a",)
    trained = False
    saved = False
    stop_early = False
    after_sampling = None

    def create_network(self, args, network_module, vae, text_encoder, unet, net_kwargs):
        return FakeNetwork(self.network_names)

    def sample_images(self, accelerator, args, epoch, step, *rest):
        from library import sampling

        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        path = Path(args.output_dir) / f"{args.output_name}_{step:06d}_00.png"
        path.write_bytes(b"png")
        sampling.notify_sample_saved(str(path))

    def train(self, args):
        FakeTrainer.seen = args
        if self.stop_early:
            return
        network = self.create_network(args, None, None, None, None, {})
        network.apply_to()
        network.load_weights(args.network_weights)
        FakeTrainer.network = network
        self.sample_images(None, args, 0, 0)
        FakeTrainer.trained = True  # past the sampling: must never be reached
        FakeTrainer.saved = True


def run_tool(monkeypatch, tmp_path, trainer, names=("lora_unet_a",), config=None):
    """Run the tool on a LoRA with `names` through a fake script."""
    parsers_module = importlib.import_module("train_network")
    script = type(sys)("fake_train_network")
    script.setup_parser = parsers_module.setup_parser
    monkeypatch.setattr(tool, "load_script", lambda name: script)
    monkeypatch.setattr(tool, "find_trainer", lambda module: trainer)
    FakeTrainer.trained = FakeTrainer.saved = False
    lora = lora_file(tmp_path, names)
    settings = {
        "output_dir": str(tmp_path / "out"),
        "sample_prompts": "prompts.txt",
        "resume": "state",
        "log_with": "wandb",
        "network_module": "networks.lora",
        "dataset_config": "gone.toml",
        **(config or {}),
    }
    (tmp_path / "run.toml").write_text(toml.dumps(settings), encoding="utf-8")
    return tool.run(
        [
            "fake_train_network.py",
            "--lora",
            lora,
            "--config_file",
            str(tmp_path / "run.toml"),
        ]
    )


def test_a_run_samples_and_stops_before_any_training_or_save(monkeypatch, tmp_path):
    assert run_tool(monkeypatch, tmp_path, type("T", (FakeTrainer,), {})) == 0
    args = FakeTrainer.seen
    assert (args.resume, args.log_with, args.dataset_config) == (None, None, None)
    assert args.train_data_dir and args.max_train_steps == 1
    assert FakeTrainer.trained is False and FakeTrainer.saved is False
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["lora_000000_00.png"]


def test_the_network_is_not_in_train_mode_once_the_weights_are_loaded(
    monkeypatch, tmp_path
):
    run_tool(monkeypatch, tmp_path, type("T", (FakeTrainer,), {}))
    network = FakeTrainer.network
    assert network.training is False
    assert all(not m.training for m in network.modules())  # the dropout too


def test_a_lora_that_fits_no_module_is_refused(monkeypatch, tmp_path, caplog):
    trainer = type("T", (FakeTrainer,), {"network_names": ("lora_unet_other",)})
    assert run_tool(monkeypatch, tmp_path, trainer) == 1
    assert not (tmp_path / "out").exists()
    assert "does not fit" in caplog.text


def test_leftover_modules_only_warn(monkeypatch, tmp_path, caplog):
    trainer = type("T", (FakeTrainer,), {})
    assert (
        run_tool(
            monkeypatch, tmp_path, trainer, ["lora_unet_a", "lora_unet_b", "lora_te_c"]
        )
        == 0
    )
    assert "2 modules of the LoRA have no place" in caplog.text


def test_a_script_that_returns_before_sampling_is_a_failure(
    monkeypatch, tmp_path, caplog
):
    trainer = type("T", (FakeTrainer,), {"stop_early": True})
    assert run_tool(monkeypatch, tmp_path, trainer) == 1
    assert "stopped before sampling" in caplog.text


def test_sampling_that_makes_no_image_is_a_failure(monkeypatch, tmp_path, caplog):
    trainer = type("T", (FakeTrainer,), {"sample_images": lambda self, *a, **k: None})
    assert run_tool(monkeypatch, tmp_path, trainer) == 1
    assert "No sample images were made" in caplog.text


def test_a_missing_lora_file_is_refused(tmp_path, caplog):
    assert (
        tool.run(["train_network.py", "--lora", str(tmp_path / "none.safetensors")])
        == 1
    )
    assert "does not exist" in caplog.text


def test_check_fit_counts_what_is_left_over():
    assert tool.check_fit({"a", "b"}, {"a", "b", "c"}) == 0
    assert tool.check_fit({"a", "b", "z"}, {"a"}) == 2
    with pytest.raises(tool.LoraDoesNotFit):
        tool.check_fit({"a"}, {"b"})
    with pytest.raises(tool.LoraDoesNotFit):
        tool.check_fit(set(), {"b"})
