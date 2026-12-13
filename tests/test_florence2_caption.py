"""Florence-2 captioning (#2994): the tool and the tab that runs it.

The model is a stand-in: no download, no GPU.
"""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import pytest
from PIL import Image

from conftest import _REPO_ROOT
from kohya_gui import florence2_caption_gui as tab

TOOL = _REPO_ROOT / "tools" / "caption_florence2.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("caption_florence2", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(tool):
    """Run the tool with a fake model on no accelerator; returns (exit code, batch sizes, tasks)."""

    def _run(*argv):
        batches, tasks = [], []

        def captions(processor, model, images, task):
            batches.append(len(images))
            tasks.append(task)
            return [f"{image.width} wide" for image in images]

        with (
            patch.object(
                tool.torch.accelerator, "current_accelerator", return_value=None
            ),
            patch.object(tool, "load_model", return_value=(None, None)),
            patch.object(tool, "generate_captions", captions),
        ):
            return tool.main([str(a) for a in argv]), batches, tasks

    return _run


def save_image(path, width=8):
    path.parent.mkdir(exist_ok=True)
    Image.new("RGB", (width, 8)).save(path)


def test_captions_every_image_in_batches(run, tmp_path):
    for i in range(3):
        save_image(tmp_path / f"{i}.png", width=10 + i)
    save_image(tmp_path / "sub" / "d.jxl")
    code, batches, tasks = run(
        tmp_path, "--batch_size=2", "--detail=short", "--prefix=sks,", "--postfix=end"
    )
    assert (code, batches, set(tasks)) == (0, [2, 1], {"<CAPTION>"})
    assert (tmp_path / "2.txt").read_text(encoding="utf-8") == "sks, 12 wide end"
    assert not (tmp_path / "sub" / "d.txt").exists()

    assert run(tmp_path, "--recursive")[1] == [1]  # only the new one, in sub/
    assert (tmp_path / "sub" / "d.txt").exists()


def test_existing_captions_are_kept_unless_overwrite(run, tmp_path):
    save_image(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("mine")
    assert run(tmp_path)[:2] == (0, [])
    assert (tmp_path / "a.txt").read_text() == "mine"
    run(tmp_path, "--overwrite")
    assert (tmp_path / "a.txt").read_text() == "8 wide"


def test_unreadable_image_is_skipped(run, tmp_path):
    (tmp_path / "bad.png").write_text("junk")
    assert run(tmp_path)[0] == 1  # nothing could be captioned
    save_image(tmp_path / "good.png")
    assert run(tmp_path, "--batch_size=2")[:2] == (0, [1])
    assert (tmp_path / "good.txt").exists() and not (tmp_path / "bad.txt").exists()


def test_images_that_share_a_caption_file(run, tmp_path):
    save_image(tmp_path / "a.jpg", width=10)
    save_image(tmp_path / "a.png", width=20)
    assert run(tmp_path)[1] == [1]
    assert (tmp_path / "a.txt").read_text() == "10 wide"


def test_caption_written_during_the_run_is_kept(tool, tmp_path):
    save_image(tmp_path / "a.png")

    def captions(*args):
        (tmp_path / "a.txt").write_text("mine")
        return ["generated"]

    with (
        patch.object(tool.torch.accelerator, "current_accelerator", return_value=None),
        patch.object(tool, "load_model", return_value=(None, None)),
        patch.object(tool, "generate_captions", captions),
    ):
        assert tool.main([str(tmp_path)]) == 0
    assert (tmp_path / "a.txt").read_text() == "mine"


def test_write_replaces_the_file_whole(tool, tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("old")
    with patch.object(tool.os, "replace", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            tool.write_caption(target, "new")
    assert target.read_text() == "old"
    tool.write_caption(target, "new")  # the leftover .part is no obstacle
    assert [f.name for f in tmp_path.iterdir()] == ["a.txt"]
    assert target.read_text() == "new"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_overwrite_does_not_follow_a_symlink(run, tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("precious")
    save_image(tmp_path / "data" / "a.png")
    for name in ("a.txt", "a.txt.part"):
        (tmp_path / "data" / name).symlink_to(outside)
    assert run(tmp_path / "data", "--overwrite")[0] == 0
    assert outside.read_text() == "precious"
    assert (tmp_path / "data" / "a.txt").read_text() == "8 wide"


def test_caption_extension(tool):
    parse = tool.setup_parser().parse_args
    assert parse(["x", "--caption_extension=caption"]).caption_extension == ".caption"
    for bad in (".PNG", ".png.", "", ".", "../x", ".png:x"):
        with pytest.raises(SystemExit):
            parse(["x", f"--caption_extension={bad}"])


@pytest.mark.parametrize(
    "loaded",
    [{"side_effect": KeyError("florence2_language")}, {"missing_keys": ["w"]}],
)
def test_original_format_model_is_refused(tool, loaded):
    def from_pretrained(*args, **kwargs):
        if "side_effect" in loaded:
            raise loaded["side_effect"]
        return None, loaded

    fake = SimpleNamespace(
        AutoProcessor=None,
        Florence2ForConditionalGeneration=SimpleNamespace(
            from_pretrained=from_pretrained
        ),
    )
    with patch.dict("sys.modules", {"transformers": fake}):
        with pytest.raises(SystemExit, match="not in the transformers Florence-2"):
            tool.load_model("microsoft/Florence-2-base", SimpleNamespace(type="cpu"))


# --- the tab -----------------------------------------------------------------


def test_tab_command_is_what_the_tool_parses(tool, tmp_path):
    with gr.Blocks() as demo:
        tab.gradio_florence2_caption_gui_tab(headless=True)
    handler = next(f for f in demo.fns.values() if f.fn is tab.caption_images)
    values = {c.label: c.value for c in handler.inputs}
    values["Image folder to caption (containing the images to caption)"] = str(tmp_path)
    values["Prefix to add to the caption"] = "-sks"
    values["Recursive"] = True
    with (
        patch.object(tab.runner, "run", return_value=0) as run,
        patch.object(tab.gr, "Info"),
    ):
        tab.caption_images(*values.values())
    argv = run.call_args.args[0]
    assert Path(argv[1]) == TOOL
    args = tool.setup_parser().parse_args(argv[2:])
    assert (args.image_folder, args.model) == (tmp_path, tool.DEFAULT_MODEL)
    assert (args.detail, args.batch_size) == ("more_detailed", 1)
    assert (args.caption_extension, args.prefix, args.postfix) == (".txt", "-sks", "")
    assert (args.recursive, args.overwrite) == (True, False)


def test_tab_offers_every_detail_level(tool):
    assert [value for _, value in tab.DETAIL_CHOICES] == list(tool.TASKS)


@pytest.mark.parametrize("folder", ["", None, "/no/such/folder"])
def test_tab_refuses_a_missing_folder(folder):
    with (
        patch.object(tab.runner, "run") as run,
        patch.object(tab.gr, "Warning") as warning,
    ):
        tab.caption_images(folder, "m", "short", 1, ".txt", "", "", False, False)
    run.assert_not_called()
    warning.assert_called_once()
