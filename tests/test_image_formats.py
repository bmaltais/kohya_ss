"""JPEG XL (#3233): the GUI and the tools handle the image files the trainer reads.

Real small .jxl files written with Pillow; no model, no GPU, no browser.
"""

import json
import os
import subprocess
import sys
import tempfile

import pytest
from gradio.context import LocalContext
from gradio.exceptions import InvalidPathError
from gradio.processing_utils import _check_allowed
from PIL import Image

from conftest import _REPO_ROOT
from kohya_gui import kontext_manual_caption_gui, manual_caption_gui
from kohya_gui.common_gui import add_pre_postfix, setup_environment
from kohya_gui.image_formats import IMAGE_EXTENSIONS, browser_preview, is_image_file
from kohya_gui_v2.tabs.dreambooth_derivations import _count_dataset_steps

SD_SCRIPTS = _REPO_ROOT / "sd-scripts"
TOOLS = _REPO_ROOT / "tools"


def save_image(path, size=(40, 20), color=(200, 30, 30)):
    Image.new("RGB", size, color).save(path)
    return str(path)


def run_tool(script, *args):
    """Run a tools/ script the way the GUI does (its environment, no shell)."""
    result = subprocess.run(
        [sys.executable, str(TOOLS / script), *map(str, args)],
        env=setup_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_extensions_match_what_sd_scripts_reads():
    """sd-scripts lists each extension in both cases; AVIF is left aside."""
    code = (
        "import json;from library.dataset import IMAGE_EXTENSIONS;"
        "print(json.dumps(IMAGE_EXTENSIONS))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=SD_SCRIPTS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    trainer = {e.lower() for e in json.loads(out.stdout.splitlines()[-1])}
    assert set(IMAGE_EXTENSIONS) == trainer - {".avif"}


def test_is_image_file_ignores_case():
    assert is_image_file("a.JXL") and is_image_file("b.Png") and is_image_file("c.bmp")
    assert not is_image_file("a.txt") and not is_image_file("jxl")


def test_prefix_and_postfix_reach_a_jxl(tmp_path):
    save_image(tmp_path / "a.jxl")
    add_pre_postfix(
        str(tmp_path), prefix="pre", postfix="post", caption_file_ext=".txt"
    )
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "pre post"


def test_v2_step_count_counts_jxl_and_bmp(tmp_path):
    folder = tmp_path / "3_subject"
    folder.mkdir()
    save_image(folder / "a.jxl")
    save_image(folder / "b.bmp")
    save_image(folder / "c.PNG")
    (folder / "c.txt").write_text("caption")
    assert _count_dataset_steps(str(tmp_path)) == 9


# --- previews ----------------------------------------------------------------


class FakeBlocks:
    """What Gradio's `_check_allowed` reads from a launched app."""

    has_launched = True

    def __init__(self, allowed_paths=()):
        self.allowed_paths = list(allowed_paths)
        self.blocked_paths = []


@pytest.fixture
def launched(monkeypatch, tmp_path):
    """A launched app that serves neither the cwd nor the temp folder."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(cwd))
    blocks = FakeBlocks()
    token = LocalContext.blocks.set(blocks)
    yield blocks
    LocalContext.blocks.reset(token)


def test_a_jxl_preview_is_a_picture_and_a_png_stays_a_path(tmp_path):
    jxl = save_image(tmp_path / "a.jxl", size=(40, 20))
    png = save_image(tmp_path / "b.png")
    preview = browser_preview(jxl)
    assert isinstance(preview, Image.Image) and preview.size == (40, 20)
    assert browser_preview(png) == png
    assert browser_preview(None) is None


def test_a_corrupt_jxl_gives_none(tmp_path):
    bad = tmp_path / "bad.jxl"
    bad.write_bytes(b"not a jpeg xl file")
    assert browser_preview(str(bad)) is None


def test_a_jxl_outside_the_allowed_folders_is_refused_like_a_png(tmp_path, launched):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    jxl = save_image(elsewhere / "a.jxl")
    png = save_image(elsewhere / "a.png")
    with pytest.raises(InvalidPathError):
        _check_allowed(png, False)  # what Gradio does with the .png path
    with pytest.raises(InvalidPathError):
        browser_preview(jxl)
    launched.allowed_paths.append(str(elsewhere))
    assert isinstance(browser_preview(jxl), Image.Image)


def test_the_manual_caption_page_shows_a_jxl_and_survives_a_bad_one(tmp_path):
    save_image(tmp_path / "a.jxl", size=(40, 20))
    (tmp_path / "b.jxl").write_bytes(b"broken")
    save_image(tmp_path / "c.png")
    (tmp_path / "a.txt").write_text("a caption")

    loaded = manual_caption_gui.load_images(str(tmp_path), ".txt")
    files = loaded[0]
    assert files == ["a.jxl", "b.jxl", "c.png"]

    outputs = manual_caption_gui.update_images(files, str(tmp_path), ".txt", "", 1)
    previews = outputs[10:15]  # five rows, five names, then the five pictures
    assert isinstance(previews[0], Image.Image) and previews[0].size == (40, 20)
    assert previews[1] is None
    assert previews[2] == str(tmp_path / "c.png")
    assert outputs[15] == "a caption"


def test_the_kontext_page_shows_a_jxl_pair(tmp_path):
    target, control = tmp_path / "target", tmp_path / "control"
    target.mkdir()
    control.mkdir()
    save_image(target / "a.jxl", size=(40, 20))
    save_image(control / "a.jxl", size=(30, 30))
    outputs = kontext_manual_caption_gui.update_images(
        ["a.jxl"], str(target), str(control), ".txt", "", 1
    )
    assert outputs[10].size == (40, 20)  # target
    assert outputs[15].size == (30, 30)  # control


def test_kontext_crop_and_save_on_a_jxl_pair(tmp_path):
    target, control = tmp_path / "target", tmp_path / "control"
    target.mkdir()
    control.mkdir()
    save_image(target / "a.jxl", size=(40, 20))
    save_image(control / "a.jxl", size=(20, 20))

    kontext_manual_caption_gui.apply_correction(
        ["a.jxl"], str(target), str(control), "Crop", True
    )

    with Image.open(target / "a.jxl") as saved:
        assert saved.width / saved.height == pytest.approx(1.0, abs=0.01)
    with Image.open(target / "original" / "a.jxl") as original:
        assert original.size == (40, 20)


# --- tools/ ------------------------------------------------------------------


def test_group_images_groups_jxl_and_upper_case_extensions(tmp_path):
    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    save_image(source / "a.jxl", size=(40, 20))
    save_image(source / "b.jxl", size=(36, 20))
    save_image(source / "c.JPG", size=(30, 20))

    run_tool("group_images.py", source, out, 3)

    assert len(list(out.glob("group-1-*.jpg"))) == 3


def test_convert_images_to_webp_reads_jxl(tmp_path):
    save_image(tmp_path / "a.jxl")
    run_tool("convert_images_to_webp.py", tmp_path, "--in_ext", "jxl")
    with Image.open(tmp_path / "a.webp") as converted:
        assert converted.size == (40, 20)


def test_crop_images_to_n_buckets_writes_its_output(tmp_path):
    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    save_image(source / "a.png", size=(40, 20))
    save_image(source / "b.png", size=(30, 20))

    run_tool("crop_images_to_n_buckets.py", source, out, 2)

    assert len(list(out.glob("group_1_*.jpg"))) == 2


# --- a blocked plug-in DLL (#3723) ---------------------------------------------


def run_with_blocked_jxl(tmp_path, code):
    """Run `code` where `import pillow_jxl` fails as a blocked DLL does."""
    (tmp_path / "pillow_jxl").mkdir()
    (tmp_path / "pillow_jxl" / "__init__.py").write_text(
        "raise ImportError('DLL load failed while importing pillow_jxl')\n"
    )
    env = setup_environment()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(_REPO_ROOT / "tests"), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_the_gui_starts_without_jpeg_xl_when_the_plugin_cannot_load(tmp_path):
    code = (
        "from conftest import load_launcher; load_launcher();"  # both GUIs
        "import kohya_gui.classic_ui;"
        "from kohya_gui.image_formats import IMAGE_EXTENSIONS, is_image_file;"
        "assert '.jxl' not in IMAGE_EXTENSIONS;"
        "assert is_image_file('a.png') and not is_image_file('a.jxl')"
    )
    result = run_with_blocked_jxl(tmp_path, code)
    assert "JPEG XL is off" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "script",
    [
        "group_images.py",
        "group_images_recommended_size.py",
        "convert_images_to_hq_jpg.py",
        "convert_images_to_webp.py",
    ],
)
def test_a_tool_starts_when_the_plugin_cannot_load(tmp_path, script):
    code = f"import runpy,sys;sys.argv=['x','--help'];runpy.run_path({str(TOOLS / script)!r}, run_name='__main__')"
    run_with_blocked_jxl(tmp_path, code)
