"""A queue of prepared trainings, run one after another by a worker thread.

The queue knows nothing of tabs, fields or TOML: it takes a `PreparedRun`, starts
its command through a `CommandRunner` and records how it ended. It never imports
Gradio and never opens a dialog; the Queue tab (`queue_tab.py`) is its page.

It lives in memory only. A run's settings can hold a token, so its files are
written (`PreparedRun.write`) when it starts, not while it waits, and the views
the queue hands out (`QueueEntry`) carry no command.

One lock (a Condition) guards all state. The worker starts a run only while
nothing else trains: not a queued run, and not a tab's own Start training (any
object with `is_running()`, given to `watch`). `launch_direct` runs a tab's own
start under the same lock, so the two cannot both begin at once.
"""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from kohya_gui.command_runner import CommandRunner, RunEnd
from kohya_gui.custom_logging import setup_logging

if TYPE_CHECKING:  # only a type here: run_preparation pulls in Gradio
    from .run_preparation import PreparedRun

log = setup_logging()

# While a Start training of a tab runs, how often the worker looks again.
_WATCH_POLL_SECONDS = 1.0


class RunStatus(Enum):
    WAITING = "Waiting"
    RUNNING = "Running"
    DONE = "Done"
    FAILED = "Failed"
    STOPPED = "Stopped"


class QueueState(Enum):
    OFF = "off"
    RUNNING = "running"
    PAUSING = "pausing"  # the current run finishes, the next does not start
    WAITING_FOR_OTHER = "waiting_for_other"  # a Start training run is going


@dataclass(frozen=True)
class QueueEntry:
    """What the page may show of a run: no command."""

    number: int
    name: str
    training_type: str
    output_dir: str
    toml_path: str  # "" until the run starts: its files are written then
    status: RunStatus
    exit_code: int | None


@dataclass(frozen=True)
class QueueSnapshot:
    version: int  # grows on every change, so a page can tell nothing changed
    state: QueueState
    entries: tuple[QueueEntry, ...]


class DuplicateRun(Exception):
    """A waiting or running entry saves the same output name in the same folder."""

    def __init__(self, existing: QueueEntry):
        super().__init__(
            f"Run {existing.number} already saves {existing.name} to {existing.output_dir}"
        )
        self.existing = existing


@dataclass
class _Record:
    number: int
    run: PreparedRun
    status: RunStatus = RunStatus.WAITING
    exit_code: int | None = None
    toml_path: str = ""
    runner: CommandRunner | None = field(default=None, repr=False)

    def view(self) -> QueueEntry:
        return QueueEntry(
            self.number,
            self.run.name,
            self.run.training_type,
            self.run.output_dir,
            self.toml_path,
            self.status,
            self.exit_code,
        )


def _output_key(run: PreparedRun) -> tuple[str, str]:
    """Where a run saves its model, spelled one way: two runs with the same key
    would overwrite each other's files."""
    folder = os.path.normcase(os.path.realpath(run.output_dir))
    return folder, os.path.normcase(run.name)


class TrainingQueue:
    def __init__(
        self,
        runner_factory: Callable[[], CommandRunner] = CommandRunner,
        environment: Callable[[], dict] | None = None,
    ):
        self._runner_factory = runner_factory
        self._environment = environment
        self._cond = threading.Condition()
        self._records: list[_Record] = []
        self._next_number = 1
        self._on = False
        self._blocked = False  # a watched Start training run is going
        self._version = 0
        self._watched: weakref.WeakSet = weakref.WeakSet()
        self._exclusive: weakref.WeakSet = weakref.WeakSet()
        self._thread: threading.Thread | None = None

    # --- what the pages call -------------------------------------------------

    def watch(self, executor, exclusive: bool = False) -> None:
        """Do not start a queued run while `executor.is_running()`. An
        `exclusive` one also keeps `launch_direct` from starting anything."""
        with self._cond:
            self._watched.add(executor)
            if exclusive:
                self._exclusive.add(executor)

    def add(self, prepared: PreparedRun) -> QueueEntry:
        """Queue a run as WAITING. Never starts the queue. Raises DuplicateRun
        when a waiting or running entry saves the same name in the same folder."""
        key = _output_key(prepared)
        with self._cond:
            for record in self._records:
                active = record.status in (RunStatus.WAITING, RunStatus.RUNNING)
                if active and _output_key(record.run) == key:
                    raise DuplicateRun(record.view())
            record = _Record(self._next_number, prepared)
            self._next_number += 1
            self._records.append(record)
            self._changed()
            return record.view()

    def start(self) -> None:
        """Run everything waiting, in order, including runs added meanwhile. When
        nothing is left the queue turns itself off."""
        with self._cond:
            self._on = True
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._work, name="training-queue", daemon=True
                )
                self._thread.start()
            self._changed()

    def pause(self) -> None:
        """The current run finishes, the next does not start."""
        with self._cond:
            self._on = False
            self._changed()

    def stop_current(self) -> bool:
        """Kill the running run's process tree and pause the queue. False when
        nothing was running."""
        with self._cond:
            self._on = False
            running = self._running_locked()
            if running is not None:
                running.runner.kill()
            self._changed()
            return running is not None

    def remove(self, number: int) -> bool:
        """Drop a WAITING run."""
        with self._cond:
            for record in self._records:
                if record.number == number and record.status is RunStatus.WAITING:
                    self._records.remove(record)
                    self._changed()
                    return True
            return False

    def clear_finished(self) -> None:
        with self._cond:
            keep = [
                r
                for r in self._records
                if r.status in (RunStatus.WAITING, RunStatus.RUNNING)
            ]
            if len(keep) != len(self._records):
                self._records = keep
                self._changed()

    def snapshot(self) -> QueueSnapshot:
        with self._cond:
            if self._running_locked() is not None:
                state = QueueState.RUNNING if self._on else QueueState.PAUSING
            elif self._on:
                state = (
                    QueueState.WAITING_FOR_OTHER
                    if self._blocked
                    else QueueState.RUNNING
                )
            else:
                state = QueueState.OFF
            entries = tuple(r.view() for r in self._records)
            return QueueSnapshot(self._version, state, entries)

    def launch_direct(self, launch: Callable[[], None], alone: bool = False) -> bool:
        """Run a tab's own start (`launch`) under the queue's lock. False, and
        `launch` not called, while a queued run is RUNNING or an exclusive
        executor runs. With `alone`, also while any watched executor runs: for
        work that must have the GPU to itself (making sample images)."""
        with self._cond:
            if self._running_locked() is not None:
                return False
            others = self._watched if alone else self._exclusive
            if any(other.is_running() for other in others):
                return False
            launch()
            return True

    # --- the worker ----------------------------------------------------------

    def _changed(self) -> None:
        self._version += 1
        self._cond.notify_all()

    def _running_locked(self) -> _Record | None:
        return next((r for r in self._records if r.status is RunStatus.RUNNING), None)

    def _work(self) -> None:
        while True:
            try:
                record = self._claim_next()
                try:
                    end = record.runner.wait_for_end()
                # One run must not kill the worker.
                except Exception as exc:  # noqa: BLE001
                    end = RunEnd(None, False, "error", f"{type(exc).__name__}: {exc}")
                self._finish(record, end)
            except Exception:
                log.exception("Training queue: unexpected error, carrying on.")
                time.sleep(_WATCH_POLL_SECONDS)

    def _claim_next(self) -> _Record:
        """Wait until the next waiting run may start, start its process (under
        the lock) and return it."""
        with self._cond:
            while True:
                waiting = next(
                    (r for r in self._records if r.status is RunStatus.WAITING), None
                )
                if self._on and waiting is None:
                    self._on = False  # drained: a run added tomorrow waits
                    self._changed()
                if not self._on:
                    self._set_blocked(False)
                    self._cond.wait()
                    continue
                self._set_blocked(any(w.is_running() for w in self._watched))
                if self._blocked:
                    self._cond.wait(timeout=_WATCH_POLL_SECONDS)
                    continue
                if self._launch(waiting):
                    return waiting

    def _set_blocked(self, blocked: bool) -> None:
        if blocked != self._blocked:
            self._blocked = blocked
            self._changed()

    def _launch(self, record: _Record) -> bool:
        """Start `record`'s process. A run that cannot start is FAILED."""
        try:
            runner = self._runner_factory()
            kwargs = {"env": self._environment()} if self._environment else {}
            command = record.run.write()
            record.toml_path = command.toml_path
            record.runner = runner
            record.status = RunStatus.RUNNING
            self._changed()
            runner.start(command.argv, **kwargs)
            return True
        except Exception as exc:  # noqa: BLE001
            record.runner = None
            record.status = RunStatus.FAILED
            log.error(
                f"Queued run {record.number} ({record.run.name}) could not start: "
                f"{type(exc).__name__}: {exc}"
            )
            self._changed()
            return False

    def _finish(self, record: _Record, end: RunEnd) -> None:
        with self._cond:
            record.exit_code = end.returncode
            if end.stopped_by_user:
                record.status = RunStatus.STOPPED
            elif end.level == "error":
                record.status = RunStatus.FAILED
            else:
                record.status = RunStatus.DONE
            record.runner = None
            label = f"Queued run {record.number} ({record.run.name})"
            if record.status is RunStatus.FAILED:
                log.error(f"{label}: {end.message}")
            else:
                log.info(f"{label}: {end.message}")
            self._changed()
