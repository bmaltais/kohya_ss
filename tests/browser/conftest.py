"""Opt-in headless-browser tests for the v2 GUI (``kohya_gui_v2.py``).

Everything under ``tests/browser`` carries the ``browser`` marker and is
deselected unless the run asks for it (``pytest -m browser tests/browser``), so
``pytest tests/`` stays free of a browser.

One GUI process serves a whole module (``gui_url``); each test gets a fresh
page. The GUI and the browser are killed by PID when the module is done.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

BROWSER_DIR = Path(__file__).resolve().parent
REPO_ROOT = BROWSER_DIR.parents[1]
STARTUP_TIMEOUT_S = 90
# How long Gradio's own start-up check of its URL is given to finish.
START_CHECK_S = 3
# Text in the GUI's own log that fails the module. With no display, any native
# dialog attempt (Tk) raises TclError "no display name".
SERVER_LOG_ERRORS = ("Traceback", "TclError", "no display name")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "browser: headless-browser test of the v2 GUI "
        "(opt-in: pytest -m browser tests/browser)",
    )


def _in_browser(item) -> bool:
    return BROWSER_DIR in Path(str(item.path)).parents


def pytest_collection_modifyitems(config, items):
    browser = [i for i in items if _in_browser(i)]
    for item in browser:
        item.add_marker(pytest.mark.browser)
    if "browser" in (config.getoption("markexpr") or ""):
        return
    config.hook.pytest_deselected(items=browser)
    items[:] = [i for i in items if not _in_browser(i)]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until_serving(url: str, port: int, proc: subprocess.Popen, log: Path) -> None:
    """Wait for the GUI to answer. Gradio checks its own URL (HEAD /, 3 s limit)
    once the port opens, and the page's first request takes about 1.5 s: a poll
    of ours made in that window doubles it and the check stops the app. So wait
    for the port, let the check finish, and only then ask for the page."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(
                f"GUI exited with {proc.returncode}:\n{log.read_text()[-2000:]}"
            )
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.25)
    time.sleep(START_CHECK_S)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(
                f"GUI exited with {proc.returncode}:\n{log.read_text()[-2000:]}"
            )
        try:
            with urllib.request.urlopen(url, timeout=30):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    pytest.fail(
        f"GUI not serving {url} after {STARTUP_TIMEOUT_S}s:\n{log.read_text()[-2000:]}"
    )


def _launch_gui(work: Path, headless: bool):
    """Run ``kohya_gui_v2.py`` on a free port (yield its URL); kill it by PID."""
    log = work / "gui.log"
    port = _free_port()
    env = dict(os.environ, GRADIO_ANALYTICS_ENABLED="False")
    # The Open / Save / Browse buttons raise a native file dialog (Tk) when no
    # path is given. A test must never reach the owner's screen, so the GUI
    # gets no display: a dialog attempt (a regression) raises TclError "no
    # display name" instead, which the log check below fails on.
    for display_var in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):
        env.pop(display_var, None)
    command = [
        sys.executable,
        str(REPO_ROOT / "kohya_gui_v2.py"),
        "--server_port",
        str(port),
        # A path that does not exist: never read the user's config.toml.
        "--config",
        str(work / "no-config.toml"),
    ]
    if headless:
        command.append("--headless")
    with open(log, "wb") as log_file:
        proc = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}/"
            _wait_until_serving(url, port, proc, log)
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    # A server-side error (a rejected value, a failed event, a native dialog
    # that found no display) never reaches the browser's console, so read it
    # from the server's own log.
    text = log.read_text()
    found = [marker for marker in SERVER_LOG_ERRORS if marker in text]
    assert not found, f"GUI log has {found}:\n{text[-3000:]}"


@pytest.fixture(scope="module")
def gui_url(tmp_path_factory):
    """The GUI as ``--headless`` runs it (no Browse buttons)."""
    yield from _launch_gui(tmp_path_factory.mktemp("gui_v2"), headless=True)


@pytest.fixture(scope="module")
def desktop_gui_url(tmp_path_factory):
    """The GUI as a person at the machine runs it: Browse buttons shown. Started
    only by the tests that ask for it."""
    yield from _launch_gui(tmp_path_factory.mktemp("gui_v2_desktop"), headless=False)


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as pw:
        try:
            chromium = pw.chromium.launch(headless=True)
        except Error as exc:  # browser binary missing
            pytest.fail(f"{exc}\nInstall it with: uv run playwright install chromium")
        try:
            yield chromium
        finally:
            chromium.close()


def _fresh_page(browser, url):
    """A fresh page on the GUI at `url`. A console error or uncaught page error
    fails the test at teardown, so no test has to remember to check for them."""
    context = browser.new_context(viewport={"width": 1400, "height": 1000})
    page = context.new_page()
    problems: list = []
    page.on(
        "console",
        lambda m: problems.append(f"console: {m.text}") if m.type == "error" else None,
    )
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.browser_errors = problems
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_selector("#v2_lora_filter")
    yield page
    context.close()
    assert not problems, "browser errors:\n" + "\n".join(problems)


@pytest.fixture
def page(browser, gui_url):
    yield from _fresh_page(browser, gui_url)


@pytest.fixture
def desktop_page(browser, desktop_gui_url):
    yield from _fresh_page(browser, desktop_gui_url)
