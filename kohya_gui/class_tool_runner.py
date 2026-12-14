import subprocess
import threading

import gradio as gr

from .command_runner import kill_process_tree


class ToolRunner:
    """Run one tool command (merge, resize, caption) so that it can be stopped.

    Each tool tab module owns one runner. ``run`` starts the command with ``Popen``,
    keeps the handle and waits, so the Gradio handler still blocks until the
    command ends. ``stop`` (the Stop button) kills the command and its
    children from another handler thread.
    """

    def __init__(self):
        self.process: subprocess.Popen | None = None
        self.stopped = False
        self._processes: list[subprocess.Popen] = []
        self._lock = threading.Lock()

    def run(self, run_cmd: list, env=None) -> int:
        """Run ``run_cmd`` (an argv list), wait, and return its exit code."""
        with self._lock:
            self._processes = [p for p in self._processes if p.poll() is None]
            if not self._processes:
                self.stopped = False
            self.process = subprocess.Popen(run_cmd, env=env)
            self._processes.append(self.process)
            process = self.process
        return process.wait()

    def is_running(self) -> bool:
        return any(p.poll() is None for p in list(self._processes))

    def stop(self) -> None:
        """Kill every running command and its children; no-op when idle.

        One runner can serve several tab instances, so overlapping runs are
        possible: all of them are stopped. ``stopped`` is set before the kill so
        that the waiting ``run`` caller already sees it when its process dies.
        """
        with self._lock:
            running = [p for p in self._processes if p.poll() is None]
            if not running:
                return
            self.stopped = True
            killed = [kill_process_tree(p.pid) for p in running]
            if not any(killed):
                self.stopped = False
                return
            # A killed process takes a moment to exit; a job started meanwhile
            # would keep the stopped flag and be reported as stopped too.
            for process in running:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass  # it ignores the kill; nothing more to do here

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
