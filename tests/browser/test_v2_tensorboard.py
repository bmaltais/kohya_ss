"""The Start / Stop tensorboard buttons in the v2 GUI, clicked for real.

The GUI runs with its own TENSORBOARD_PORT (``tensorboard_port``). The unit
tests with a fake server are in ``tests/test_tensorboard.py``; this one proves
the real TensorBoard answers, is shared between tabs, and stops.
"""

import socket
import time
import urllib.request

import pytest

from kohya_gui.class_tensorboard import visibility

from .test_v2_gui_browser import open_sections, select_tab

pytestmark = pytest.mark.skipif(
    not visibility, reason="the GUI hides the buttons (no tensorboard, or no AVX)"
)


def answers(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def eventually(condition, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return False


def logs_folder(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "events.out.tfevents.0").write_text("x")
    return str(folder)


def press(page, label):
    page.locator(".v2-training-tab:visible").get_by_role("button", name=label).click()


def set_logging_dir(page, training_type, value):
    open_sections(page, training_type)
    box = page.locator(
        f"#v2_{training_type}_logging_dir textarea, "
        f"#v2_{training_type}_logging_dir input"
    ).first
    box.fill(value)
    box.blur()  # sends the value before the click that follows


def toast(page, text):
    page.locator(".toast-body", has_text=text).first.wait_for(
        state="visible", timeout=30000
    )
    page.locator(".toast-close").first.click()


def test_start_and_stop_work_and_are_shared_between_tabs(
    page, tmp_path, tensorboard_port
):
    url = f"http://127.0.0.1:{tensorboard_port}/"
    set_logging_dir(page, "lora", str(tmp_path / "missing"))
    press(page, "Start tensorboard")
    toast(page, "does not exist or has no logs")
    assert not answers(tensorboard_port)

    set_logging_dir(page, "lora", logs_folder(tmp_path, "lora_logs"))
    press(page, "Start tensorboard")
    toast(page, "TensorBoard is running")
    assert urllib.request.urlopen(url).status == 200

    # Another tab replaces it with its own folder; the port keeps answering.
    select_tab(page, "DreamBooth", "dreambooth")
    set_logging_dir(page, "dreambooth", logs_folder(tmp_path, "db_logs"))
    press(page, "Start tensorboard")
    toast(page, "TensorBoard is running")
    assert urllib.request.urlopen(url).status == 200

    # Stop on a tab that did not start it still ends it.
    select_tab(page, "LoRA", "lora")
    press(page, "Stop tensorboard")
    assert eventually(lambda: not answers(tensorboard_port))
