"""#3655, #2399: the GUI's own start-up check of its local URL.

Gradio 6's `networking.url_ok` is one `httpx.head(url, timeout=3)` that honours
proxies and gives up at the first timeout, so a system proxy, a slow first page
(a big page on a slow PC or under an antivirus scan) or a blocked loopback made
launch() raise "When localhost is not accessible, a shareable link must be
created". `launch_ui` replaces it with `wait_for_local_server`.
"""

import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from gradio import networking

from kohya_gui import launcher_common
from kohya_gui.launcher_common import (
    install_local_startup_check,
    wait_for_local_server,
)


class _Handler(BaseHTTPRequestHandler):
    delay = 0.0
    status = 200

    def do_HEAD(self):
        time.sleep(self.delay)
        self.send_response(self.status)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    """Start a local HEAD server; returns its URL. Closed at teardown."""
    servers = []

    def start(delay=0.0, status=200):
        handler = type("H", (_Handler,), {"delay": delay, "status": status})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def real_gradio_check(monkeypatch):
    """Restore `networking.url_ok` after a test that installs the check."""
    monkeypatch.setattr(networking, "url_ok", networking.url_ok)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_answers_ok(serve):
    assert wait_for_local_server(serve())


@pytest.mark.parametrize("status", [401, 302])
def test_accepts_the_status_codes_gradio_accepts(serve, status):
    assert wait_for_local_server(serve(status=status))


def test_rejects_an_error_status(serve):
    assert not wait_for_local_server(serve(status=500), deadline=0.5, interval=0.1)


def test_first_page_slower_than_gradios_3_seconds_passes(serve):
    assert wait_for_local_server(serve(delay=4))


def test_a_proxy_variable_pointing_nowhere_is_ignored(serve, monkeypatch):
    dead = f"http://127.0.0.1:{_free_port()}"
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, dead)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert wait_for_local_server(serve(), deadline=5)


def test_nothing_listening_fails_after_the_deadline_and_says_why(caplog):
    url = f"http://127.0.0.1:{_free_port()}/"
    start = time.monotonic()
    with caplog.at_level(logging.ERROR):
        assert not wait_for_local_server(url, deadline=0.5, interval=0.1)
    assert 0.5 <= time.monotonic() - start < 4
    text = " ".join(r.getMessage() for r in caplog.records)
    assert url in text
    assert "firewall" in text and "antivirus" in text and "VPN" in text


def test_retries_until_the_server_comes_up():
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)

    def start_late():
        time.sleep(0.5)
        server.serve_forever(poll_interval=0.05)

    threading.Thread(target=start_late, daemon=True).start()
    try:
        assert wait_for_local_server(
            f"http://127.0.0.1:{port}/", deadline=8, interval=0.2
        )
    finally:
        server.shutdown()
        server.server_close()


def test_install_replaces_gradios_check_for_local_urls(serve, real_gradio_check):
    original = networking.url_ok
    install_local_startup_check("127.0.0.1")
    assert networking.url_ok is not original
    assert networking.url_ok(serve())


def test_install_leaves_other_urls_to_gradio(real_gradio_check, monkeypatch):
    asked = []
    monkeypatch.setattr(launcher_common, "_GRADIO_URL_OK", asked.append)
    install_local_startup_check("127.0.0.1")
    networking.url_ok("https://abc123.gradio.live")
    assert asked == ["https://abc123.gradio.live"]


def test_install_covers_the_listen_host_and_never_stacks(
    real_gradio_check, monkeypatch
):
    seen = []
    monkeypatch.setattr(
        launcher_common, "wait_for_local_server", lambda url, **kw: seen.append(url)
    )
    install_local_startup_check("192.168.1.5")
    first = networking.url_ok
    install_local_startup_check("192.168.1.5")
    networking.url_ok("http://192.168.1.5:7860/")
    assert seen == ["http://192.168.1.5:7860/"]
    assert first is not networking.url_ok  # rebuilt from Gradio's own, not wrapped


def test_launch_ui_installs_the_check(real_gradio_check):
    import gradio as gr

    original = networking.url_ok
    launched = {}
    blocks = gr.Blocks()
    blocks.launch = lambda **kw: launched.update(kw)
    launcher_common.launch_ui(blocks, {"server_name": "127.0.0.1"})
    assert launched == {"server_name": "127.0.0.1"}
    assert networking.url_ok is not original
