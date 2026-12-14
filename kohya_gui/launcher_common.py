"""Launch behaviour shared by `kohya_gui.py` and the classic GUI (`classic_ui.py`).

One argument parser, one startup sequence, one launch-parameter assembly and one
exposure warning, so the two launchers cannot drift apart (auth, proxy bypass and
the `--listen`/`--share` warning are security behaviour).
"""

import argparse
import os
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import gradio as gr
import httpx
from gradio import networking

from .common_gui import (
    HEADLESS_RECOMMENDATION_MESSAGE,
    ensure_local_bypasses_proxy,
    should_recommend_headless,
)
from .custom_logging import setup_logging
from .localization_ext import add_javascript
from .offline_assets import install_offline_template_patches

log = setup_logging()

LOCAL_HOSTS = (None, "127.0.0.1", "localhost", "::1")

# Same codes as gradio.networking.url_ok (401/302 when auth or a redirect is set).
_OK_STATUSES = (200, 401, 301, 302, 303, 307, 308)
# Gradio's own check, kept to answer for URLs that are not this GUI's (share links).
_GRADIO_URL_OK = networking.url_ok

EXPOSURE_WARNING = (
    "The GUI is reachable from other machines (--listen/--share) without --username and --password: "
    "anyone who can reach it can run training and read or write files as this user."
)

# The console stays busy while the GUI runs, which looks like a hang when no
# browser opens (#3655).
READY_MESSAGE = (
    "The GUI is ready: open {url} in your browser. Keep this window open while you "
    "use it. (Start with --inbrowser to have the page open by itself.)"
)


def initialize_arg_parser() -> argparse.ArgumentParser:
    """The command-line flags every launcher accepts, with the same meaning."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="./config.toml",
        help="Path to the toml config file for interface defaults",
    )
    parser.add_argument("--debug", action="store_true", help="Debug on")
    parser.add_argument(
        "--classic", action="store_true", help="Open the classic GUI (v27 and older)"
    )
    parser.add_argument(
        "--listen",
        type=str,
        default="127.0.0.1",
        help="IP to listen on for connections to Gradio",
    )
    parser.add_argument(
        "--username", type=str, default="", help="Username for authentication"
    )
    parser.add_argument(
        "--password", type=str, default="", help="Password for authentication"
    )
    parser.add_argument(
        "--server_port", type=int, default=0, help="Port to run the server listener on"
    )
    parser.add_argument("--inbrowser", action="store_true", help="Open in browser")
    parser.add_argument("--share", action="store_true", help="Share the gradio UI")
    parser.add_argument(
        "--headless",
        action="store_true",
        help=(
            "Run without local GUI dialogs: hide file/folder picker buttons and "
            "skip easygui overwrite confirmation (required for remote/SSH; "
            "existing models are overwritten without a prompt)"
        ),
    )
    parser.add_argument(
        "--language", type=str, default=None, help="Set custom language"
    )
    parser.add_argument(
        "--do_not_use_shell",
        action="store_true",
        help="Accepted for compatibility; has no effect because commands never use a shell",
    )
    parser.add_argument(
        "--do_not_share", action="store_true", help="Do not share the gradio UI"
    )
    parser.add_argument(
        "--root_path",
        type=str,
        default=None,
        help="`root_path` for Gradio to enable reverse proxy support. e.g. /kohya_ss",
    )
    return parser


def quiet_tensorflow_logging() -> None:
    """Quiet TF's C++ INFO noise (oneDNN notices) if a user installs it for the WD14 Keras path.

    TensorFlow is no longer a dependency (transformers 5 dropped its TF/Jax paths).
    setdefault keeps user/shell overrides. Matches setup_environment() for train
    subprocesses (TF_ENABLE_ONEDNN_OPTS).
    """
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def prepare_startup(kwargs: dict) -> bool:
    """Process-wide setup before the UI is built; returns the `headless` flag."""
    quiet_tensorflow_logging()
    # Offline HTML patch first so localization's TemplateResponse wrapper (if any)
    # still chains through GrRoutesTemplateResponse after CDN/font rewrites.
    install_offline_template_patches()
    # Add custom JavaScript if specified
    add_javascript(kwargs.get("language"))
    # TensorBoard listens where the GUI does (127.0.0.1 unless --listen widens it);
    # a TENSORBOARD_HOST set by the user wins.
    if kwargs.get("listen"):
        os.environ.setdefault("TENSORBOARD_HOST", kwargs["listen"])
    headless = kwargs.get("headless", False)
    log.info(f"headless: {headless}")
    if should_recommend_headless(headless):
        log.warning(HEADLESS_RECOMMENDATION_MESSAGE)
    return headless


def build_launch_params(kwargs: dict, allowed_paths, shell_params: dict) -> dict:
    """Assemble the keyword arguments for `Blocks.launch()`; None values are dropped."""
    launch_params = {
        "server_name": kwargs.get("listen"),
        "auth": (
            (kwargs["username"], kwargs["password"])
            if kwargs.get("username") and kwargs.get("password")
            else None
        ),
        "server_port": (
            kwargs.get("server_port", 0) if kwargs.get("server_port", 0) > 0 else None
        ),
        "inbrowser": kwargs.get("inbrowser", False),
        "share": (
            False if kwargs.get("do_not_share", False) else kwargs.get("share", False)
        ),
        "root_path": kwargs.get("root_path", None),
        "debug": kwargs.get("debug", False),
        "allowed_paths": allowed_paths,
        # Gradio 6: app-level shell params belong on launch(), not Blocks().
        **shell_params,
    }
    # Filter out None values so only valid parameters reach `launch`.
    return {k: v for k, v in launch_params.items() if v is not None}


def warn_if_exposed(launch_params: dict) -> None:
    """Warn when the GUI is reachable from other machines without authentication."""
    exposed = launch_params.get("share") or (
        launch_params.get("server_name") not in LOCAL_HOSTS
    )
    if exposed and "auth" not in launch_params:
        log.warning(EXPOSURE_WARNING)


def wait_for_local_server(
    url: str,
    *,
    deadline: float = 20.0,
    request_timeout: float = 10.0,
    interval: float = 0.5,
) -> bool:
    """Wait until the GUI answers at its own `url`; False after `deadline` seconds.

    Gradio's own check is one `httpx.head(timeout=3)` through the system proxy that
    gives up at the first timeout (#3655, #2399). This one never uses a proxy, as it
    only probes the GUI's own address, and keeps retrying timeouts and refused
    connections until the deadline: the first page of a big GUI can take over 3 s on
    a slow PC or under an antivirus scan.
    """
    end = time.monotonic() + deadline
    while True:
        # A request may not run past the deadline: cap its timeout by the time left.
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        try:
            response = httpx.head(
                url,
                timeout=min(request_timeout, remaining),
                verify=False,
                trust_env=False,
            )
            if response.status_code in _OK_STATUSES:
                return True
        except httpx.HTTPError:
            pass
        remaining = end - time.monotonic()
        if remaining > 0:
            time.sleep(min(interval, remaining))
    log.error(
        f"The GUI could not reach its own address {url} within {deadline:g} s. "
        "A firewall, antivirus or VPN program that blocks local connections is the "
        "likely cause: allow connections to 127.0.0.1 for this program, or turn "
        "that software off, then start the GUI again."
    )
    return False


def install_local_startup_check(
    server_name, after_check: Callable[[], None] | None = None
) -> None:
    """Make `Blocks.launch()` use `wait_for_local_server` for the GUI's own URL.

    launch() looks `networking.url_ok` up when it runs, so replacing the module
    attribute is enough. Other URLs (the share link) still go to Gradio's check,
    which may need the proxy. `after_check` runs once the local check is done:
    launch() has made its other request to its own address (`startup-events`)
    just before, so nothing else needs the proxy bypass. When the GUI answers, the
    console says where to open it.
    """
    local_hosts = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
    local_hosts.add(server_name or "127.0.0.1")

    def url_ok(url: str) -> bool:
        if urlsplit(url).hostname in local_hosts:
            try:
                ready = wait_for_local_server(url)
            finally:
                if after_check:
                    after_check()
            if ready:
                log.info(READY_MESSAGE.format(url=url))
            return ready
        return _GRADIO_URL_OK(url)

    networking.url_ok = url_ok


def launch_ui(ui_interface: gr.Blocks, launch_params: dict) -> None:
    """Warn on exposure, make the local startup requests proxy-proof, then launch."""
    warn_if_exposed(launch_params)
    # Gradio's requests to its own address must not go through an HTTP proxy
    # (#2399); only until the startup check, so the user's proxy rules (a Windows
    # `<local>` exclusion, for one) apply to everything after it.
    restore_proxy_env = ensure_local_bypasses_proxy(launch_params.get("server_name"))
    install_local_startup_check(
        launch_params.get("server_name"), after_check=restore_proxy_env
    )
    try:
        ui_interface.launch(**launch_params)
    finally:
        restore_proxy_env()
