import subprocess
import threading
from typing import Optional

import gradio as gr

from .class_command_executor import kill_process_tree


class ToolRunner:
    """Run one tool command (merge, resize) so that it can be stopped.

    Each tool tab owns one runner. ``run`` starts the command with ``Popen``,
    keeps the handle and waits, so the Gradio handler still blocks until the
    command ends. ``stop`` (the Stop button) kills the command and its
    children from another handler thread.
    """

    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.stopped = False
        self._lock = threading.Lock()

    def run(self, run_cmd: list, env=None) -> int:
        """Run ``run_cmd`` (an argv list), wait, and return its exit code."""
        with self._lock:
            self.stopped = False
            self.process = subprocess.Popen(run_cmd, env=env)
            process = self.process
        return process.wait()

    def is_running(self) -> bool:
        process = self.process
        return process is not None and process.poll() is None

    def stop(self) -> None:
        """Kill the running command and its children; no-op when idle."""
        with self._lock:
            if self.is_running() and kill_process_tree(self.process.pid):
                self.stopped = True

    def stop_button(self) -> gr.Button:
        """Add a Stop button wired to this runner (call inside a Gradio layout)."""
        button = gr.Button("Stop", variant="stop")
        button.click(self.stop, show_progress=False)
        return button

    def report(self, log, returncode: int, action: str) -> None:
        """Log how a run ended: stopped, done (exit 0) or failed.

        ``action`` is a present participle, for example ``"merging"``.
        """
        if self.stopped:
            log.info(f"Stopped {action}.")
        elif returncode == 0:
            log.info(f"Done {action}...")
        else:
            log.error(
                f"{action.capitalize()} failed (exit code {returncode}), see the console"
            )
