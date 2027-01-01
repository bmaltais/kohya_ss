import atexit
import importlib.util
import os
import socket
import subprocess
import sys
import time
import webbrowser

import gradio as gr


def check_avx_support():
    try:
        import cpuinfo

        info = cpuinfo.get_cpu_info()
        return "avx" in info.get("flags", [])
    except Exception:  # noqa: BLE001
        return False  # best effort: any failure means no AVX


visibility = bool(importlib.util.find_spec("tensorboard") and check_avx_support())

from .command_runner import kill_process_tree
from .common_gui import setup_environment
from .custom_logging import setup_logging

log = setup_logging()

# How long Start waits for TensorBoard to answer, and Stop for it to exit.
START_TIMEOUT_S = 20
STOP_TIMEOUT_S = 10


class TensorboardManager:
    DEFAULT_TENSORBOARD_PORT = 6006
    # Logs and samples are not for the network: the launchers widen this to the
    # --listen address (TENSORBOARD_HOST), so TensorBoard listens where the GUI does.
    DEFAULT_TENSORBOARD_HOST = "127.0.0.1"

    # One TensorBoard per GUI: every tab's manager shares this process, as they
    # share the port. Start on any tab replaces it, Stop on any tab ends it, so
    # both buttons stay on show: no tab knows what the others did.
    proc = None

    def __init__(self, logging_dir, headless: bool = False):
        self.logging_dir = logging_dir
        self.headless = headless
        self.tensorboard_port = int(
            os.environ.get("TENSORBOARD_PORT", self.DEFAULT_TENSORBOARD_PORT)
        )
        self.tensorboard_host = os.environ.get(
            "TENSORBOARD_HOST", self.DEFAULT_TENSORBOARD_HOST
        )
        # Where this machine reaches it: a wildcard address is not one to connect to.
        self.local_host = (
            "127.0.0.1"
            if self.tensorboard_host in ("", "0.0.0.0", "::")
            else self.tensorboard_host
        )
        url_host = f"[{self.local_host}]" if ":" in self.local_host else self.local_host
        self.url = f"http://{url_host}:{self.tensorboard_port}"

        self.gradio_interface()

    def build_command(self, logging_dir):
        # As a module: Smart App Control blocks the unsigned tensorboard.exe (#3723).
        return [
            sys.executable,
            "-m",
            "tensorboard.main",
            "--logdir",
            logging_dir,
            "--host",
            self.tensorboard_host,
            "--port",
            str(self.tensorboard_port),
        ]

    def answers(self):
        """True when something accepts connections on the TensorBoard port."""
        try:
            with socket.create_connection(
                (self.local_host, self.tensorboard_port), timeout=0.5
            ):
                return True
        except OSError:
            return False

    def refuse(self, message):
        log.error(message)
        gr.Warning(message)

    def start_tensorboard(self, logging_dir=None):
        if (
            not logging_dir
            or not os.path.isdir(logging_dir)
            or not os.listdir(logging_dir)
        ):
            return self.refuse(
                f"TensorBoard not started: the logging folder {logging_dir or '(not set)'} "
                "does not exist or has no logs."
            )

        self.stop_process()
        if self.answers():
            return self.refuse(
                f"TensorBoard not started: something already answers on port {self.tensorboard_port}. "
                "Stop it, or set TENSORBOARD_PORT to another port."
            )

        run_cmd = self.build_command(logging_dir)
        log.info(f"Starting TensorBoard: {run_cmd}")
        try:
            proc = subprocess.Popen(run_cmd, env=setup_environment())
        except OSError as e:
            return self.refuse(f"Failed to start TensorBoard: {e}")
        TensorboardManager.proc = proc

        deadline = time.monotonic() + START_TIMEOUT_S
        while proc.poll() is None:
            if self.answers():
                break
            if time.monotonic() > deadline:
                self.stop_process()
                return self.refuse(
                    f"TensorBoard did not answer on port {self.tensorboard_port} within {START_TIMEOUT_S} s."
                )
            time.sleep(0.2)
        else:
            TensorboardManager.proc = None
            return self.refuse(
                f"TensorBoard exited with code {proc.returncode}. Port {self.tensorboard_port} "
                "may be in use: set TENSORBOARD_PORT to another port."
            )

        log.info(f"TensorBoard is running at {self.url}")
        gr.Info(f"TensorBoard is running at {self.url}")
        if not self.headless:
            webbrowser.open(self.url)

    @classmethod
    def stop_process(cls):
        """End the shared TensorBoard and wait for it, so a restart finds the port free."""
        proc, cls.proc = cls.proc, None
        if proc is None or proc.poll() is not None:
            return
        log.info("Stopping TensorBoard...")
        kill_process_tree(proc.pid)
        try:
            proc.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log.error(
                f"TensorBoard (pid {proc.pid}) did not exit in {STOP_TIMEOUT_S} s."
            )

    def gradio_interface(self):

        with gr.Row():
            button_start_tensorboard = gr.Button(
                value="Start tensorboard",
                elem_id="myTensorButton",
                visible=visibility,
            )
            button_stop_tensorboard = gr.Button(
                value="Stop tensorboard",
                visible=visibility,
                elem_id="myTensorButtonStop",
            )
            gr.Button(
                value="Open tensorboard",
                elem_id="myTensorButton",
                visible=not visibility,
                link=self.url,
            )
            # One queue for every tab's buttons: a Start that waits for its
            # process must not race another tab's Start or Stop over it.
            button_start_tensorboard.click(
                self.start_tensorboard,
                inputs=[self.logging_dir],
                show_progress=False,
                concurrency_id="tensorboard",
            )
            button_stop_tensorboard.click(
                self.stop_process,
                show_progress=False,
                concurrency_id="tensorboard",
            )


# The GUI's exit ends TensorBoard.
atexit.register(TensorboardManager.stop_process)
