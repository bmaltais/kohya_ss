import atexit
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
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


visibility = bool(shutil.which("tensorboard") and check_avx_support())

from .class_command_executor import kill_process_tree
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
    # share the port. Start on any tab replaces it, Stop on any tab ends it.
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

        self.gradio_interface()

    def get_button_states(self, started=False):
        return gr.Button(
            visible=visibility and (not started or self.headless)
        ), gr.Button(visible=visibility and (started or self.headless))

    def build_command(self, logging_dir):
        return [
            "tensorboard",
            "--logdir",
            logging_dir,
            "--host",
            self.tensorboard_host,
            "--port",
            str(self.tensorboard_port),
        ]

    def answers(self):
        """True when something accepts connections on the TensorBoard port."""
        host = (
            "127.0.0.1"
            if self.tensorboard_host in ("", "0.0.0.0", "::")
            else self.tensorboard_host
        )
        try:
            with socket.create_connection((host, self.tensorboard_port), timeout=0.5):
                return True
        except OSError:
            return False

    def refuse(self, message):
        log.error(message)
        gr.Warning(message)
        return self.get_button_states(started=False)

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

        url = f"http://localhost:{self.tensorboard_port}"
        log.info(f"TensorBoard is running at {url}")
        gr.Info(f"TensorBoard is running at {url}")
        if not self.headless:
            webbrowser.open(url)
        return self.get_button_states(started=True)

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

    def stop_tensorboard(self):
        self.stop_process()
        return self.get_button_states(started=False)

    def gradio_interface(self):

        with gr.Row():
            button_start_tensorboard = gr.Button(
                value="Start tensorboard",
                elem_id="myTensorButton",
                visible=visibility,
            )
            button_stop_tensorboard = gr.Button(
                value="Stop tensorboard",
                visible=visibility and self.headless,
                elem_id="myTensorButtonStop",
            )
            gr.Button(
                value="Open tensorboard",
                elem_id="myTensorButton",
                visible=not visibility,
                link=f"http://localhost:{self.tensorboard_port}",
            )
            button_start_tensorboard.click(
                self.start_tensorboard,
                inputs=[self.logging_dir],
                outputs=[button_start_tensorboard, button_stop_tensorboard],
                show_progress=False,
            )
            button_stop_tensorboard.click(
                self.stop_tensorboard,
                outputs=[button_start_tensorboard, button_stop_tensorboard],
                show_progress=False,
            )


# The GUI's exit ends TensorBoard. atexit does not run on SIGTERM (kill, systemd,
# docker stop), so turn it into a normal exit when nobody else handles it.
atexit.register(TensorboardManager.stop_process)
if (
    threading.current_thread() is threading.main_thread()
    and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
