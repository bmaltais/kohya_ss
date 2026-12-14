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


def test_retries_until_the_server_comes_up(monkeypatch):
    # The first attempt is refused (faked: on Windows a closed port takes ~2 s to
    # refuse, so a server started "late" is often up before the first try ends).
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    calls = []
    real_head = launcher_common.httpx.head

    def refused_once_head(*args, **kwargs):
        calls.append(time.monotonic())
        if len(calls) == 1:
            raise launcher_common.httpx.ConnectError("refused")
        return real_head(*args, **kwargs)

    monkeypatch.setattr(launcher_common.httpx, "head", refused_once_head)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        assert wait_for_local_server(url, deadline=8, interval=0.1)
        assert len(calls) == 2
    finally:
        server.shutdown()
        server.server_close()


def test_a_request_never_runs_past_the_deadline():
    """A server that accepts and never answers: each request is capped by the time left."""
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/"
        start = time.monotonic()
        assert not wait_for_local_server(
            url, deadline=1.0, request_timeout=5.0, interval=0.1
        )
        elapsed = time.monotonic() - start
    assert elapsed < 2.0, elapsed


def test_install_replaces_gradios_check_for_local_urls(serve, real_gradio_check):
    original = networking.url_ok
    install_local_startup_check("127.0.0.1")
    assert networking.url_ok is not original
    assert networking.url_ok(serve())


def test_the_console_says_where_to_open_the_gui_once_it_answers(
    serve, real_gradio_check, caplog
):
    url = serve()
    install_local_startup_check("127.0.0.1")
    with caplog.at_level(logging.INFO):
        assert networking.url_ok(url)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert f"open {url} in your browser" in text
    assert "--inbrowser" in text


def test_the_console_does_not_say_ready_when_the_gui_does_not_answer(
    real_gradio_check, monkeypatch, caplog
):
    monkeypatch.setattr(launcher_common, "wait_for_local_server", lambda url: False)
    install_local_startup_check("127.0.0.1")
    with caplog.at_level(logging.INFO):
        assert not networking.url_ok("http://127.0.0.1:7860/")
    assert "ready" not in caplog.text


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


def test_install_hands_back_the_environment_after_the_local_check(
    real_gradio_check, serve
):
    done = []
    install_local_startup_check("127.0.0.1", after_check=lambda: done.append(1))
    assert networking.url_ok(serve())
    assert done == [1]


def test_launch_ui_really_launches_behind_an_unreachable_proxy_and_restores_env(
    real_gradio_check, monkeypatch
):
    """Real Blocks.launch(): its startup request and the local check bypass a
    dead proxy, and the proxy variables are the user's own again afterwards."""
    import gradio as gr

    dead = f"http://127.0.0.1:{_free_port()}"
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(var, dead)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("GRADIO_SSR_MODE", "False")
    with gr.Blocks() as blocks:
        gr.Markdown("hi")
    try:
        launcher_common.launch_ui(
            blocks,
            {
                "server_name": "127.0.0.1",
                "prevent_thread_lock": True,
                "quiet": True,
                "ssr_mode": False,
            },
        )
        assert blocks.is_running
    finally:
        blocks.close()
    import os

    assert "NO_PROXY" not in os.environ and "no_proxy" not in os.environ
    assert os.environ["HTTP_PROXY"] == dead
