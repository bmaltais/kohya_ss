"""Run one long command (a training) as a child process, with no widget.

``CommandRunner`` starts the process, tees its output into a short tail, kills
the process tree and reports how it ended. The buttons of a tab
(``class_command_executor.CommandExecutor``) and the v2 training queue
(``kohya_gui_v2.training_queue``) are built on it. Nothing here imports Gradio
or opens a dialog.
"""

import codecs
import collections
import subprocess
import sys
import threading
from typing import BinaryIO, Deque, NamedTuple, Optional, TextIO, Tuple

import psutil

from .custom_logging import setup_logging
from .redaction import redact_command

# Set up logging
log = setup_logging()

# How many trailing log lines to attach to a failure summary.
_DEFAULT_LOG_TAIL_LINES = 40

# Bytes read from the child's pipe at a time (read1 returns what is available).
_READ_CHUNK_BYTES = 8192


def tail_lines(text: Optional[str], max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Return the last ``max_lines`` lines of ``text`` (empty-safe)."""
    if not text:
        return ""
    lines = text.splitlines()
    if max_lines <= 0:
        return ""
    return "\n".join(lines[-max_lines:])


def read_log_tail(path: str, max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Read the last ``max_lines`` lines from a log file; empty if missing."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return tail_lines(f.read(), max_lines=max_lines)
    except OSError:
        return ""


def drain_stream_to_buffer(
    stream: BinaryIO,
    buffer: Deque[str],
    *,
    dest: Optional[TextIO] = None,
) -> None:
    """Read bytes from ``stream`` into ``buffer`` by line, echoing to ``dest``.

    Used to tee subprocess output so a short failure tail is available without
    hiding live console logs. Safe to call on a background thread.

    Output is echoed as it arrives and never newline-translated, so a ``\\r``
    redraw (tqdm) stays on one console line. ``buffer`` gets one entry per
    ``\\n``-terminated line: the last ``\\r`` frame of it, not every frame.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""

    def feed(text: str) -> None:
        nonlocal pending
        if not text:
            return
        if dest is not None:
            try:
                dest.write(text)
                dest.flush()
            except (OSError, UnicodeEncodeError):
                # Console gone, or one that cannot show the text (legacy
                # Windows code page): drop it, keep draining.
                pass
        *lines, pending = (pending + text).split("\n")
        for line in lines:
            buffer.append(line.rstrip("\r").rsplit("\r", 1)[-1])
        # A long-lived tqdm bar sends many \r frames and no \n: keep only the
        # last frame (and any trailing \r, so a \r\n split across reads works).
        cut = pending.rstrip("\r").rfind("\r")
        if cut >= 0:
            pending = pending[cut + 1 :]

    try:
        while chunk := stream.read1(_READ_CHUNK_BYTES):
            feed(decoder.decode(chunk))
        feed(decoder.decode(b"", final=True))
        if pending:
            buffer.append(pending.rstrip("\r").rsplit("\r", 1)[-1])
    except (OSError, ValueError):
        # Stream closed underfoot (process exit) — ignore.
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def summarize_training_end(
    returncode: Optional[int],
    *,
    user_stopped: bool = False,
    log_tail: str = "",
) -> Tuple[str, str]:
    """Build a (level, message) pair for end-of-training status.

    Levels: ``info`` or ``error``. User-initiated stop is always reported
    as cancelled (info), even when the OS exit code is non-zero.
    """
    if user_stopped:
        return "info", "Training was stopped by the user."

    if returncode is None:
        return "info", "Training has ended."

    if returncode == 0:
        return "info", "Training has ended successfully (exit code 0)."

    msg = f"Training failed with exit code {returncode}."
    if log_tail and log_tail.strip():
        msg = f"{msg}\n\nLast log lines:\n{log_tail.strip()}"
    return "error", msg


def kill_process_tree(pid: int) -> bool:
    """Kill the process ``pid`` and all its children. True if it was killed.

    Shared by the training runner (``CommandRunner``) and the tool tabs
    (``ToolRunner``).
    """
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
        log.info("The running process has been terminated.")
        return True
    except psutil.NoSuchProcess:
        # Explicitly handle the case where the process does not exist
        log.info(
            "The process does not exist. It might have terminated before the kill command was issued."
        )
    except Exception as e:
        # General exception handling for any other errors
        log.info(f"Error when terminating process: {e}")
    return False


class RunEnd(NamedTuple):
    """How a run ended: the exit code, whether a person stopped it, and the
    ``summarize_training_end`` level and message (a failure carries the log
    tail)."""

    returncode: Optional[int]
    stopped_by_user: bool
    level: str
    message: str


class CommandRunner:
    """One child process at a time: start it, kill it, wait for its end."""

    def __init__(self):
        self.process = None
        self._stopped_by_user = False
        self._output_lines: Deque[str] = collections.deque(
            maxlen=_DEFAULT_LOG_TAIL_LINES
        )
        self._tee_thread: Optional[threading.Thread] = None

    def start(self, run_cmd, **kwargs) -> bool:
        """
        Start a command if no other command is currently running.

        Parameters:
        - run_cmd: The argv list to execute (never a shell string).
        - **kwargs: Additional keyword arguments to pass to subprocess.Popen.

        Returns False when a command is already running, True once started.
        """
        if self.is_running():
            log.info("The command is already running. Please wait for it to finish.")
            return False

        # Reconstruct the safe command string for display
        log.info(f"Executing command: {redact_command(run_cmd)}")

        self._stopped_by_user = False
        self._output_lines = collections.deque(maxlen=_DEFAULT_LOG_TAIL_LINES)
        self._tee_thread = None

        # Tee child stdout/stderr into a ring buffer (and the console) so
        # failure summaries can include a traceback tail. Skip if the
        # caller already redirected either stream. The pipe stays binary:
        # text mode would turn every tqdm "\r" into a new line (#3607).
        tee_output = "stdout" not in kwargs and "stderr" not in kwargs
        popen_kwargs = dict(kwargs)
        if tee_output:
            popen_kwargs["stdout"] = subprocess.PIPE
            popen_kwargs["stderr"] = subprocess.STDOUT

        # Execute the command securely
        self.process = subprocess.Popen(run_cmd, **popen_kwargs)
        log.debug("Command executed.")

        if tee_output and self.process.stdout is not None:
            self._tee_thread = threading.Thread(
                target=drain_stream_to_buffer,
                args=(self.process.stdout, self._output_lines),
                kwargs={"dest": sys.stdout},
                name="command-runner-tee",
                daemon=True,
            )
            self._tee_thread.start()
        return True

    def kill(self) -> bool:
        """Kill the running command and its child processes. True if one was
        killed (the run then counts as stopped by the user)."""
        if self.is_running():
            # Set before the kill: the waiting thread can see the process exit
            # before this one goes on, and would report the run as failed.
            self._stopped_by_user = True
            if kill_process_tree(self.process.pid):
                return True
            self._stopped_by_user = False
        else:
            self.process = None
            log.info("There is no running process to kill.")
        return False

    def _join_tee(self, timeout: float = 2.0) -> None:
        thread = self._tee_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _collect_log_tail(self) -> str:
        """Prefer teed process lines; fall back to GUI setup.log."""
        self._join_tee()
        if self._output_lines:
            return "\n".join(self._output_lines)
        # custom_logging writes the GUI log here (cwd-relative).
        return read_log_tail("setup.log", max_lines=_DEFAULT_LOG_TAIL_LINES)

    def wait_for_end(self) -> RunEnd:
        """Block until the process has exited, then say how it ended."""
        while self.is_running():
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                log.debug("Waiting for training to end...")

        returncode: Optional[int] = None
        if self.process is not None:
            # Ensure returncode is populated after the process has exited.
            returncode = self.process.poll()
            if returncode is None:
                returncode = self.process.returncode

        include_tail = returncode not in (None, 0) and not self._stopped_by_user
        log_tail = self._collect_log_tail() if include_tail else ""
        level, message = summarize_training_end(
            returncode,
            user_stopped=self._stopped_by_user,
            log_tail=log_tail,
        )
        return RunEnd(returncode, self._stopped_by_user, level, message)

    def is_running(self) -> bool:
        """
        Check if the command is currently running.

        Returns:
        - bool: True if the command is running, False otherwise.
        """
        return self.process is not None and self.process.poll() is None
