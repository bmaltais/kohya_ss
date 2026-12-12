"""The Start / Stop tensorboard buttons (``class_tensorboard.TensorboardManager``).

A tiny socket server stands in for TensorBoard (``fake_tensorboard``); one test
runs the real thing. Nothing here needs a display, a GPU or a free default port.
"""

import os
import shutil
import socket
import sys
import urllib.request

import gradio as gr
import pytest

from kohya_gui import class_tensorboard, launcher_common

# test_tensorboard_visibility.py reloads the module, which makes a new class, so
# the tests look it up through the module (class_tensorboard.TensorboardManager).

# argv: host, port, logdir. Binds like TensorBoard and idles until it is killed.
SERVER = (
    "import socket, sys, time\n"
    "s = socket.socket()\n"
    "s.bind((sys.argv[1], int(sys.argv[2])))\n"
    "s.listen()\n"
    "time.sleep(60)\n"
)
EXITS = "import sys; sys.exit(3)"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


opened = []


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(class_tensorboard.webbrowser, "open", opened.append)
    monkeypatch.setenv("TENSORBOARD_PORT", str(free_port()))
    monkeypatch.delenv("TENSORBOARD_HOST", raising=False)
    monkeypatch.setattr(class_tensorboard, "visibility", True)
    opened.clear()
    yield
    class_tensorboard.TensorboardManager.stop_process()


@pytest.fixture
def toasts(monkeypatch):
    seen = {"warning": [], "info": []}
    monkeypatch.setattr(gr, "Warning", seen["warning"].append)
    monkeypatch.setattr(gr, "Info", seen["info"].append)
    return seen


@pytest.fixture
def fake_tensorboard(monkeypatch):
    def build(self, logging_dir):
        return [
            sys.executable,
            "-c",
            SERVER,
            self.tensorboard_host,
            str(self.tensorboard_port),
            logging_dir,
        ]

    monkeypatch.setattr(class_tensorboard.TensorboardManager, "build_command", build)


@pytest.fixture
def logs(tmp_path):
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "events.out.tfevents.0").write_text("x")
    return str(folder)


def manager(headless=False):
    with gr.Blocks():
        return class_tensorboard.TensorboardManager(
            logging_dir=gr.Textbox(), headless=headless
        )


def started(buttons):
    start, stop = buttons
    return not start.visible and stop.visible


def test_tensorboard_imports_without_pkg_resources():
    # #3679: tensorboard 2.19 imported pkg_resources, which setuptools 84 dropped.
    import tensorboard.default  # noqa: F401


@pytest.mark.parametrize("folder", [None, "", "missing", "empty"])
def test_a_bad_logging_folder_warns_and_starts_nothing(
    folder, tmp_path, toasts, monkeypatch
):
    if folder == "missing":
        folder = str(tmp_path / "missing")
    elif folder == "empty":
        folder = str(tmp_path)
    monkeypatch.setattr(
        class_tensorboard.TensorboardManager,
        "build_command",
        lambda *a: pytest.fail("started"),
    )
    buttons = manager().start_tensorboard(folder)
    assert not started(buttons)
    assert class_tensorboard.TensorboardManager.proc is None
    assert len(toasts["warning"]) == 1
    assert (folder or "(not set)") in toasts["warning"][0]


def test_a_process_that_exits_is_reported(logs, toasts, monkeypatch):
    monkeypatch.setattr(
        class_tensorboard.TensorboardManager,
        "build_command",
        lambda *a: [sys.executable, "-c", EXITS],
    )
    buttons = manager().start_tensorboard(logs)
    assert not started(buttons)
    assert class_tensorboard.TensorboardManager.proc is None
    assert "exited with code 3" in toasts["warning"][0]
    assert "TENSORBOARD_PORT" in toasts["warning"][0]


def test_something_else_on_the_port_is_not_replaced(
    logs, toasts, fake_tensorboard, monkeypatch
):
    mgr = manager()
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", mgr.tensorboard_port))
        foreign.listen()
        buttons = mgr.start_tensorboard(logs)
    assert not started(buttons)
    assert class_tensorboard.TensorboardManager.proc is None
    assert "already answers" in toasts["warning"][0]


def test_every_tab_shares_one_tensorboard(tmp_path, logs, toasts, fake_tensorboard):
    first, second = manager(), manager()
    assert started(first.start_tensorboard(logs))
    old = class_tensorboard.TensorboardManager.proc
    other = tmp_path / "other"
    other.mkdir()
    (other / "events").write_text("x")
    assert started(second.start_tensorboard(str(other)))
    assert old.poll() is not None
    assert class_tensorboard.TensorboardManager.proc.args[-1] == str(other)
    assert second.answers()
    # Stop on the tab that did not start it still ends it.
    assert not started(first.stop_tensorboard())
    assert class_tensorboard.TensorboardManager.proc is None
    assert not second.answers()


def test_stop_then_start_finds_the_port_free(logs, toasts, fake_tensorboard):
    mgr = manager()
    assert started(mgr.start_tensorboard(logs))
    mgr.stop_tensorboard()
    assert not mgr.answers()
    assert started(mgr.start_tensorboard(logs))
    assert toasts["warning"] == []
    assert len(toasts["info"]) == 2
    assert len(opened) == 2  # the browser opens once the server answers


def test_headless_never_opens_a_browser(logs, toasts, fake_tensorboard):
    assert manager(headless=True).start_tensorboard(logs)
    assert opened == []


def test_it_listens_on_localhost_unless_told_otherwise(monkeypatch):
    assert manager().tensorboard_host == "127.0.0.1"
    monkeypatch.setenv("TENSORBOARD_HOST", "10.0.0.5")
    assert manager().tensorboard_host == "10.0.0.5"
    assert "10.0.0.5" in manager().build_command("logs")


@pytest.mark.parametrize(
    "preset, listen, expected",
    [
        (None, "0.0.0.0", "0.0.0.0"),
        ("10.0.0.5", "0.0.0.0", "10.0.0.5"),
        (None, "", None),
    ],
)
def test_the_launchers_widen_tensorboard_to_the_listen_address(
    preset, listen, expected, monkeypatch
):
    monkeypatch.setattr(
        launcher_common, "install_offline_template_patches", lambda: None
    )
    monkeypatch.setattr(launcher_common, "add_javascript", lambda language: None)
    if preset:
        monkeypatch.setenv("TENSORBOARD_HOST", preset)
    launcher_common.prepare_startup({"listen": listen, "headless": True})
    assert os.environ.get("TENSORBOARD_HOST") == expected


@pytest.mark.skipif(not shutil.which("tensorboard"), reason="tensorboard not installed")
def test_the_real_tensorboard_starts_and_stops(logs, toasts):
    mgr = manager()
    assert started(mgr.start_tensorboard(logs))
    with urllib.request.urlopen(f"http://127.0.0.1:{mgr.tensorboard_port}/") as page:
        assert page.status == 200
    mgr.stop_tensorboard()
    assert not mgr.answers()
