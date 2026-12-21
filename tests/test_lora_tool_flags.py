"""The Resize LoRA, Merge LoRA and Merge FLUX LoRA tabs pass --svd_method,
--concat/--shuffle and --clip_l/--t5xxl (and their save paths) to sd-scripts.
Each flag is absent at its default, and every command parses with the script's own
``setup_parser()``."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from kohya_gui import flux_merge_lora_gui, merge_lora_gui, resize_lora_gui
from kohya_gui.class_tool_runner import ToolRunner

SD_SCRIPTS = Path(__file__).resolve().parents[1] / "sd-scripts"
# The scripts run as `python networks/<script>.py`, so both folders are on their path.
for folder in (SD_SCRIPTS / "networks", SD_SCRIPTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def parse(cmd):
    """Parse a built command with the target script's parser; a bad flag exits."""
    script = Path(next(token for token in cmd if token.endswith(".py"))).stem
    parser = importlib.import_module(script).setup_parser()
    return parser.parse_args(cmd[2:])


@pytest.fixture
def run():
    with patch.object(ToolRunner, "run", return_value=0) as mock_run:
        yield mock_run


def built(mock_run):
    assert mock_run.called, "the tab did not run the script"
    return mock_run.call_args[0][0]


@pytest.fixture
def files(tmp_path):
    names = {}
    for name in ("a", "b", "clip", "t5", "flux"):
        path = tmp_path / f"{name}.safetensors"
        path.write_bytes(b"")
        names[name] = str(path)
    names["out"] = str(tmp_path / "out.safetensors")
    return names


# ------------------------------------------------------------------ Resize LoRA


def resize(files, svd_method=None, niter=2):
    extra = {} if svd_method is None else {"svd_method": svd_method}
    resize_lora_gui.resize_lora(
        files["a"],
        4,
        files["out"],
        "fp16",
        "cpu",
        "None",
        "0.9",
        False,
        niter,
        **extra,
    )


def test_resize_default_command_has_no_svd_method(run, files):
    resize(files)
    cmd = built(run)
    assert "--svd_method" not in cmd
    assert cmd[cmd.index("--svd_lowrank_niter") + 1] == "2"
    assert parse(cmd).svd_method == "merged"


def test_resize_merged_sends_no_flag(run, files):
    resize(files, "merged")
    assert "--svd_method" not in built(run)


def test_resize_qr_sends_flag_and_drops_the_ignored_niter(run, files):
    resize(files, "qr")
    cmd = built(run)
    assert cmd[cmd.index("--svd_method") + 1] == "qr"
    assert "--svd_lowrank_niter" not in cmd
    assert parse(cmd).svd_method == "qr"


# ------------------------------------------------------------------ Merge LoRA


def merge(files, sdxl=False, **flags):
    tab = object.__new__(merge_lora_gui.GradioMergeLoRaTab)
    tab.merge_lora(
        "",
        sdxl,
        files["a"],
        files["b"],
        "",
        "",
        0.5,
        0.5,
        0.0,
        0.0,
        files["out"],
        "float",
        "fp16",
        **flags,
    )


@pytest.mark.parametrize("sdxl", [False, True])
def test_merge_default_command_has_no_concat_or_shuffle(run, files, sdxl):
    merge(files, sdxl)
    cmd = built(run)
    assert "--concat" not in cmd
    assert "--shuffle" not in cmd
    args = parse(cmd)
    assert not args.concat and not args.shuffle


@pytest.mark.parametrize("sdxl", [False, True])
@pytest.mark.parametrize("flag", ["concat", "shuffle"])
def test_merge_sends_each_flag_alone(run, files, sdxl, flag):
    merge(files, sdxl, **{flag: True})
    cmd = built(run)
    other = "shuffle" if flag == "concat" else "concat"
    assert f"--{flag}" in cmd
    assert f"--{other}" not in cmd
    args = parse(cmd)
    assert getattr(args, flag) and not getattr(args, other)


# ------------------------------------------------------------- Merge FLUX LoRA


def flux_merge(files, **flags):
    tab = object.__new__(flux_merge_lora_gui.GradioFluxMergeLoRaTab)
    with patch.object(flux_merge_lora_gui, "needs_diffusers_flag") as needs:
        needs.return_value = flags.pop("diffusers", False)
        with patch.object(flux_merge_lora_gui, "log") as log:
            tab.merge_flux_lora(
                files["flux"],
                files["a"],
                "",
                "",
                "",
                1.0,
                0.0,
                0.0,
                0.0,
                files["out"],
                "float",
                "fp16",
                "cpu",
                "cpu",
                False,
                False,
                False,
                **flags,
            )
    return log


def test_flux_default_command_has_no_text_encoder_flags(run, files):
    flux_merge(files)
    cmd = built(run)
    for flag in ("--clip_l", "--clip_l_save_to", "--t5xxl", "--t5xxl_save_to"):
        assert flag not in cmd
    args = parse(cmd)
    assert args.clip_l is None and args.t5xxl is None


def test_flux_sends_both_text_encoders_with_their_save_paths(run, files, tmp_path):
    flux_merge(
        files,
        clip_l=files["clip"],
        clip_l_save_to=str(tmp_path / "clip_out.safetensors"),
        t5xxl=files["t5"],
        t5xxl_save_to=str(tmp_path / "t5_out.safetensors"),
    )
    cmd = built(run)
    args = parse(cmd)
    assert args.clip_l == files["clip"]
    assert args.clip_l_save_to == str(tmp_path / "clip_out.safetensors")
    assert args.t5xxl == files["t5"]
    assert args.t5xxl_save_to == str(tmp_path / "t5_out.safetensors")


def test_flux_sends_only_the_text_encoder_that_is_set(run, files, tmp_path):
    flux_merge(
        files, clip_l=files["clip"], clip_l_save_to=str(tmp_path / "c.safetensors")
    )
    cmd = built(run)
    assert "--clip_l" in cmd and "--t5xxl" not in cmd and "--t5xxl_save_to" not in cmd


@pytest.mark.parametrize(
    "flags, reason",
    [
        ({"clip_l": "clip"}, "both the clip_l model"),
        ({"clip_l_save_to": "x.safetensors"}, "both the clip_l model"),
        ({"t5xxl": "t5"}, "both the t5xxl model"),
        ({"t5xxl_save_to": "x.safetensors"}, "both the t5xxl model"),
        (
            {"clip_l": "clip", "clip_l_save_to": "x.safetensors", "diffusers": True},
            "Diffusers",
        ),
    ],
)
def test_flux_refuses_a_text_encoder_the_script_would_reject(run, files, flags, reason):
    flags = {k: files.get(v, v) if isinstance(v, str) else v for k, v in flags.items()}
    log = flux_merge(files, **flags)
    run.assert_not_called()
    assert reason in log.error.call_args.args[0]


def test_flux_refuses_a_missing_text_encoder_file(run, files, tmp_path):
    log = flux_merge(
        files,
        clip_l=str(tmp_path / "missing.safetensors"),
        clip_l_save_to=str(tmp_path / "x.safetensors"),
    )
    run.assert_not_called()
    assert log.info.called
