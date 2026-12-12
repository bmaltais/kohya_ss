"""Opt-in headless-browser tests for the v2 GUI (``kohya_gui_v2.py``).

Everything under ``tests/browser`` carries the ``browser`` marker and is
deselected unless the run asks for it (``pytest -m browser tests/browser``), so
``pytest tests/`` stays free of a browser.

One GUI process serves the whole run (``gui_url``). A test gets a fresh page
(``page``), or, when it only looks, the one page the module shares, put back
in its first view before each test (``first_view_page``). The GUI and the
browser are killed by PID at the end of the run.
"""

import contextlib
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import pytest

BROWSER_DIR = Path(__file__).resolve().parent
REPO_ROOT = BROWSER_DIR.parents[1]
STARTUP_TIMEOUT_S = 90
# `Blocks.launch()` prints this once the server is up and its start-up check
# (networking.url_ok) has passed, with share off (gradio/blocks.py).
READY_LINE = "To create a public link"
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


def _wait_until_serving(url: str, proc: subprocess.Popen, log: Path) -> None:
    """Wait for the GUI to answer: first for the line `launch()` prints once the
    server has passed its own start-up check (READY_LINE), then for the page."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while READY_LINE not in log.read_text(errors="replace"):
        if proc.poll() is not None:
            pytest.fail(
                f"GUI exited with {proc.returncode}:\n{log.read_text()[-2000:]}"
            )
        if time.monotonic() > deadline:
            pytest.fail(
                f"GUI not ready after {STARTUP_TIMEOUT_S}s:\n{log.read_text()[-2000:]}"
            )
        time.sleep(0.1)
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=30):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    pytest.fail(
        f"GUI not serving {url} after {STARTUP_TIMEOUT_S}s:\n{log.read_text()[-2000:]}"
    )


def _launch_gui(work: Path, headless: bool, tensorboard_port: int = 0):
    """Run ``kohya_gui_v2.py`` on a free port (yield its URL); kill it by PID.
    ``tensorboard_port`` is the port its Start tensorboard button uses."""
    log = work / "gui.log"
    port = _free_port()
    # PYTHONUNBUFFERED: the log is a file, so without it READY_LINE sits in a buffer.
    env = dict(os.environ, GRADIO_ANALYTICS_ENABLED="False", PYTHONUNBUFFERED="1")
    env["TENSORBOARD_PORT"] = str(tensorboard_port or _free_port())
    env["TENSORBOARD_HOST"] = "127.0.0.1"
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
            _wait_until_serving(url, proc, log)
            yield url
        finally:
            # A failed test can leave the GUI's TensorBoard running.
            with contextlib.suppress(psutil.NoSuchProcess):  # it just exited
                for child in psutil.Process(proc.pid).children(recursive=True):
                    child.kill()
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


@pytest.fixture(scope="session")
def tensorboard_port():
    """The port the ``gui_url`` GUI's Start tensorboard button uses, never 6006."""
    return _free_port()


@pytest.fixture(scope="session")
def gui_url(tmp_path_factory, tensorboard_port):
    """The GUI as ``--headless`` runs it (no Browse buttons)."""
    yield from _launch_gui(
        tmp_path_factory.mktemp("gui_v2"),
        headless=True,
        tensorboard_port=tensorboard_port,
    )


@pytest.fixture(scope="session")
def desktop_gui_url(tmp_path_factory):
    """The GUI as a person at the machine runs it: Browse buttons shown. Started
    only by the tests that ask for it."""
    yield from _launch_gui(tmp_path_factory.mktemp("gui_v2_desktop"), headless=False)


@pytest.fixture(scope="session")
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


def reset_first_view(page):
    """Put a shared page back as a person first sees it: LoRA tab, Essentials
    the only section open, 1400 px wide, scrolled to the top, no toast."""
    page.set_viewport_size({"width": 1400, "height": 1000})
    page.get_by_role("tab", name="LoRA", exact=True).first.click()
    page.evaluate("""() => {
            document.querySelectorAll(".v2-training-tab .label-wrap.open").forEach((lw) => {
                if (!lw.closest('[id$="_section_essentials"]')) lw.click();
            });
            document.querySelectorAll(".toast-close").forEach((b) => b.click());
            window.scrollTo(0, 0);
        }""")
    page.locator("#v2_lora_filter").wait_for(state="visible")


@pytest.fixture(scope="module")
def shared_page(browser, gui_url):
    yield from _fresh_page(browser, gui_url)


@pytest.fixture
def first_view_page(shared_page):
    """The module's shared page, in its first view; browser errors are
    checked after each test, as for a fresh page."""
    reset_first_view(shared_page)
    yield shared_page
    problems = list(shared_page.browser_errors)
    shared_page.browser_errors.clear()
    assert not problems, "browser errors:\n" + "\n".join(problems)
