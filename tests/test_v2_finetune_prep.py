"""Finetune tab, Dataset Preparation: captions -> the metadata JSON (#v2 aid).

Model level: the Blocks are built, never launched. One test runs the real
sd-scripts caption script on a tiny folder; the others fake the process.
"""

import json
import os
import sys

import gradio as gr
import pytest
from PIL import Image
from test_preset_commands import SD_SCRIPTS, Parsers, cli_problems

from kohya_gui.class_tool_runner import ToolRunner
from kohya_gui_v2 import finetune_prep
from kohya_gui_v2.finetune_prep import (
    caption_argv,
    find_problem,
    metadata_path,
    normalize_caption_extension,
    prepare_metadata,
)
from kohya_gui_v2.tabs.finetune_tab import finetune_tab


def make_folder(root, names=("a", "b"), caption=".txt", name="img folder"):
    """A folder (with a space in its name) of tiny images and their captions."""
    folder = root / name
    folder.mkdir()
    for stem in names:
        (folder / f"{stem}.png").write_bytes(b"x")
        if caption:
            (folder / f"{stem}{caption}").write_text(f"caption of {stem}")
    return str(folder)


class FakeRunner:
    """Stands in for ToolRunner: `behaviour(argv)` returns the exit code."""

    def __init__(self, behaviour, stopped=False):
        self.behaviour = behaviour
        self.stopped = stopped
        self.argvs = []

    def run(self, run_cmd, env=None):
        self.argvs.append(run_cmd)
        return self.behaviour(run_cmd)

    def report(self, log, returncode, action):
        pass


def writes_json(argv):
    with open(argv[-1], "w", encoding="utf-8") as f:
        json.dump({"fresh": {"caption": "new"}}, f)
    return 0


def test_argv_is_accepted_by_the_scripts_own_parser(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SD_SCRIPTS / "finetune"))
    parser = Parsers().get("merge_captions_to_metadata")
    folder = make_folder(tmp_path)
    argv = caption_argv(folder, str(tmp_path / "out dir" / "m.json"), ".txt")
    assert argv[:2] == [sys.executable, finetune_prep.CAPTION_SCRIPT]
    assert os.path.isfile(argv[1])
    assert cli_problems(parser, "merge_captions_to_metadata", argv[2:]) == []
    args = parser.parse_args(argv[2:])
    assert (args.train_data_dir, args.caption_extension, args.full_path) == (
        folder,
        ".txt",
        True,
    )


@pytest.mark.parametrize(
    "typed, expected",
    [("", ".caption"), (None, ".caption"), ("txt", ".txt"), (" .cap ", ".cap")],
)
def test_caption_extension_is_normalised(typed, expected):
    assert normalize_caption_extension(typed) == expected


def test_metadata_path_defaults_to_the_output_directory(tmp_path):
    assert metadata_path(str(tmp_path), "") == str(tmp_path / "meta_cap.json")
    assert metadata_path("", "") == ""
    assert metadata_path(str(tmp_path), " x.json ") == os.path.abspath("x.json")


def test_problems_are_named_before_anything_runs(tmp_path):
    out = str(tmp_path / "out" / "meta_cap.json")
    full = make_folder(tmp_path)
    assert find_problem(full, ".txt", out) == ""
    assert os.path.isdir(tmp_path / "out")  # the folder is made

    assert "Train data dir" in find_problem("", ".txt", out)
    assert "does not exist" in find_problem(str(tmp_path / "nope"), ".txt", out)
    assert "Set the Output directory" in find_problem(full, ".txt", "")
    assert "is a folder" in find_problem(full, ".txt", full)

    # images one level down (the LoRA `10_name` layout): not found
    parent = tmp_path / "parent"
    parent.mkdir()
    make_folder(parent, name="10_concept")
    assert "No images directly in" in find_problem(str(parent), ".txt", out)

    # a caption file missing: counted and named
    os.remove(os.path.join(full, "b.txt"))
    message = find_problem(full, ".txt", out)
    assert "1 of 2 images have no .txt caption" in message and "b.png" in message
    assert "caption" in find_problem(full, ".caption", out)  # wrong extension


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions"
)
def test_unwritable_metadata_folder_is_named(tmp_path):
    folder = make_folder(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        message = find_problem(folder, ".txt", str(locked / "m.json"))
    finally:
        locked.chmod(0o700)
    assert "not writable" in message


def test_success_replaces_the_old_file_and_leaves_no_part(tmp_path):
    folder = make_folder(tmp_path)
    out = tmp_path / "meta_cap.json"
    out.write_text('{"stale": {"caption": "old"}}')
    runner = FakeRunner(writes_json)
    result = prepare_metadata(folder, str(tmp_path), ".txt", "", runner)
    assert result.path == str(out)
    assert json.loads(out.read_text()) == {"fresh": {"caption": "new"}}
    assert not list(tmp_path.glob("*.part"))
    # the script wrote to the .part file, never to the real one
    assert runner.argvs[0][-1].endswith(".part")


@pytest.mark.parametrize(
    "returncode, stopped, words",
    [(1, False, "exit code 1"), (-9, True, "Stopped")],
)
def test_a_failed_or_stopped_run_keeps_the_old_file(
    tmp_path, returncode, stopped, words
):
    folder = make_folder(tmp_path)
    out = tmp_path / "meta_cap.json"
    out.write_text('{"keep": {"caption": "me"}}')

    def partial(argv):
        with open(argv[-1], "w", encoding="utf-8") as f:
            f.write("{")  # half a file
        return returncode

    result = prepare_metadata(
        folder, str(tmp_path), ".txt", "", FakeRunner(partial, stopped=stopped)
    )
    assert result.path == ""
    assert words in result.message and "was not changed" in result.message
    assert json.loads(out.read_text()) == {"keep": {"caption": "me"}}
    assert not list(tmp_path.glob("*.part"))


def test_a_file_that_cannot_be_replaced_is_named(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("in use")

    folder = make_folder(tmp_path)
    monkeypatch.setattr(finetune_prep.os, "replace", locked)
    result = prepare_metadata(
        folder, str(tmp_path), ".txt", "", FakeRunner(writes_json)
    )
    assert result.path == ""
    assert "Cannot replace" in result.message and "meta_cap.json" in result.message
    assert not list(tmp_path.glob("*.part"))


def test_image_extensions_follow_the_systems_case_rule(tmp_path):
    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "a.JpG").write_bytes(b"x")
    (folder / "a.txt").write_text("caption")
    problem = find_problem(str(folder), ".txt", str(tmp_path / "m.json"))
    assert (problem == "") == (os.path.normcase(".JpG") == ".jpg")


def test_a_problem_does_not_start_the_script(tmp_path):
    runner = FakeRunner(writes_json)
    result = prepare_metadata("", str(tmp_path), ".txt", "", runner)
    assert result.path == "" and "Train data dir" in result.message
    assert runner.argvs == []


def test_the_real_script_drops_stale_entries(tmp_path):
    """The script alone merges into an existing file; the .part file does not."""
    folder = make_folder(tmp_path)
    stale = os.path.join(folder, "deleted.png")
    out = tmp_path / "meta_cap.json"
    out.write_text(json.dumps({stale: {"caption": "gone", "tags": "old"}}))

    result = prepare_metadata(folder, str(tmp_path), ".txt", "", ToolRunner())

    assert result.path == str(out), result.message
    keys = json.loads(out.read_text(encoding="utf-8"))
    assert sorted(keys) == [
        os.path.join(folder, "a.png"),
        os.path.join(folder, "b.png"),
    ]  # absolute keys, the folder name has a space
    assert keys[os.path.join(folder, "a.png")] == {"caption": "caption of a"}


def test_the_real_script_lists_a_jxl_image(tmp_path):
    """sd-scripts reads .jxl only through the pillow_jxl plug-in (#3233)."""
    folder = make_folder(tmp_path, names=("a",))
    Image.new("RGB", (8, 8)).save(os.path.join(folder, "b.jxl"))
    with open(os.path.join(folder, "b.txt"), "w", encoding="utf-8") as f:
        f.write("caption of b")

    result = prepare_metadata(folder, str(tmp_path), ".txt", "", ToolRunner())

    assert result.path, result.message
    keys = json.loads((tmp_path / "meta_cap.json").read_text(encoding="utf-8"))
    assert os.path.join(folder, "b.jxl") in keys


# --- the accordion on the tab -------------------------------------------------


def build_tab():
    with gr.Blocks() as demo:
        _, names, components = finetune_tab(headless=True)
    return demo, dict(zip(names, components))


def prepare_fn(demo):
    (fn,) = [f for f in demo.fns.values() if f.fn.__name__ == "do_prepare"]
    return fn


def test_the_button_reads_the_tabs_fields_and_fills_in_json():
    demo, comps = build_tab()
    fn = prepare_fn(demo)
    assert fn.inputs[:3] == [
        comps["train_data_dir"],
        comps["output_dir"],
        comps["caption_extension"],
    ]
    assert fn.outputs == [comps["in_json"]]
    labels = {getattr(b, "value", None) for b in demo.blocks.values()}
    assert {"Prepare metadata", "Stop"} <= labels


def test_the_button_fills_in_json_on_success_and_leaves_it_on_failure(
    tmp_path, monkeypatch
):
    demo, _ = build_tab()
    fn = prepare_fn(demo).fn
    folder = make_folder(tmp_path)
    monkeypatch.setattr(finetune_prep, "runner", FakeRunner(writes_json))
    filled = fn(folder, str(tmp_path), ".txt", "")
    assert isinstance(filled, gr.Textbox)
    assert filled.value == str(tmp_path / "meta_cap.json")

    untouched = fn("", str(tmp_path), ".txt", "")
    assert not isinstance(untouched, gr.Textbox)  # gr.update(): no change
