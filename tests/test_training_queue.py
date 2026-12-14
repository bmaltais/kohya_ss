"""`kohya_gui_v2/training_queue.py`: runs go one after another through real short
`python -c` children. Waits are on a condition with a timeout, never a fixed
sleep, and nothing here uses a POSIX-only signal or path (CI also runs Windows).
"""

import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import pytest

from kohya_gui import command_runner
from kohya_gui_v2.run_preparation import LaunchCommand
from kohya_gui_v2.training_queue import (
    DuplicateRun,
    QueueState,
    RunStatus,
    TrainingQueue,
)

WAIT_SECONDS = 30
TOKEN = "hf_secret_token_for_the_test"

APPEND_NAME = "import sys; open(sys.argv[1], 'a').write(sys.argv[2] + '\\n')"
WAIT_FOR_FILE = (
    "import os, sys, time\n"
    "while not os.path.exists(sys.argv[1]):\n"
    "    time.sleep(0.02)\n"
)


def eventually(predicate, what="the condition", timeout=WAIT_SECONDS):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


@dataclass
class ChildRun:
    """What the queue needs of a `PreparedRun`, with a command of the test's own."""

    name: str
    output_dir: str
    argv: list
    training_type: str = "lora"

    def write(self):
        return LaunchCommand(self.argv, f"{self.name}.toml")


def run(tmp_path, name="lora", argv=(), code="pass", folder=None):
    """A run of a real child process: `python -c code *argv`."""
    return ChildRun(
        name,
        str(folder or tmp_path / "out"),
        [sys.executable, "-c", code, *map(str, argv)],
    )


def gated(tmp_path, name, gate):
    return run(tmp_path, name, [gate], WAIT_FOR_FILE)


@pytest.fixture
def queue():
    q = TrainingQueue()
    yield q
    q.stop_current()  # leave no child behind, whatever the test did


def status_of(q, number):
    return next(e.status for e in q.snapshot().entries if e.number == number)


def wait_status(q, number, status):
    eventually(lambda: status_of(q, number) is status, f"run {number} {status.name}")


def wait_state(q, state):
    eventually(lambda: q.snapshot().state is state, f"the queue {state.name}")


def test_runs_go_in_order(queue, tmp_path):
    order = tmp_path / "order.txt"
    for name in ("a", "b", "c"):
        queue.add(run(tmp_path, name, [order, name], APPEND_NAME))
    queue.start()
    wait_state(queue, QueueState.OFF)
    assert order.read_text().split() == ["a", "b", "c"]
    assert [e.status for e in queue.snapshot().entries] == [RunStatus.DONE] * 3
    assert [e.exit_code for e in queue.snapshot().entries] == [0, 0, 0]


def test_a_failed_run_is_recorded_and_the_next_runs(queue, tmp_path):
    queue.add(run(tmp_path, "bad", code="import sys; sys.exit(3)"))
    queue.add(run(tmp_path, "good"))
    queue.start()
    wait_state(queue, QueueState.OFF)
    bad, good = queue.snapshot().entries
    assert (bad.status, bad.exit_code) == (RunStatus.FAILED, 3)
    assert good.status is RunStatus.DONE


def test_a_command_that_cannot_start_fails_and_the_next_runs(queue, tmp_path):
    missing = run(tmp_path, "missing")
    missing.argv = [str(tmp_path / "no-such-program")]
    queue.add(missing)
    unwritable = run(tmp_path, "unwritable")
    unwritable.write = lambda: (tmp_path / "no-such-folder" / "a.toml").open("x")
    queue.add(unwritable)
    queue.add(run(tmp_path, "good"))
    queue.start()
    wait_state(queue, QueueState.OFF)
    first, folder_gone, second = queue.snapshot().entries
    assert (first.status, first.exit_code) == (RunStatus.FAILED, None)
    assert folder_gone.status is RunStatus.FAILED
    assert second.status is RunStatus.DONE


def test_stop_marks_the_run_stopped_and_pauses_the_queue(queue, tmp_path):
    gate = tmp_path / "never"
    queue.add(gated(tmp_path, "long", gate))
    queue.add(run(tmp_path, "next"))
    queue.start()
    wait_status(queue, 1, RunStatus.RUNNING)
    assert queue.stop_current() is True
    wait_status(queue, 1, RunStatus.STOPPED)
    wait_state(queue, QueueState.OFF)
    assert status_of(queue, 2) is RunStatus.WAITING
    assert queue.stop_current() is False  # nothing is running now


def test_a_stopped_run_is_not_reported_failed_however_fast_its_end_is_seen(
    monkeypatch,
):
    """The waiting thread may see the process exit before `kill` returns."""
    runner = command_runner.CommandRunner()
    runner.start([sys.executable, "-c", "import time; time.sleep(60)"])
    ends = []
    waiter = threading.Thread(target=lambda: ends.append(runner.wait_for_end()))
    waiter.start()
    real_kill = command_runner.kill_process_tree

    def kill_and_let_the_waiter_finish(pid):
        killed = real_kill(pid)
        waiter.join(timeout=WAIT_SECONDS)
        return killed

    monkeypatch.setattr(
        command_runner, "kill_process_tree", kill_and_let_the_waiter_finish
    )
    assert runner.kill() is True
    assert ends[0].stopped_by_user is True
    assert ends[0].level == "info"


def test_pause_lets_the_current_run_finish_and_holds_the_next(queue, tmp_path):
    gate = tmp_path / "gate"
    queue.add(gated(tmp_path, "first", gate))
    queue.add(run(tmp_path, "second"))
    queue.start()
    wait_status(queue, 1, RunStatus.RUNNING)
    queue.pause()
    assert queue.snapshot().state is QueueState.PAUSING
    gate.touch()
    wait_status(queue, 1, RunStatus.DONE)
    wait_state(queue, QueueState.OFF)
    assert status_of(queue, 2) is RunStatus.WAITING
    queue.start()
    wait_status(queue, 2, RunStatus.DONE)


def test_the_queue_turns_off_when_drained_and_a_later_add_does_not_start(
    queue, tmp_path
):
    queue.add(run(tmp_path, "a"))
    queue.start()
    wait_state(queue, QueueState.OFF)
    queue.add(run(tmp_path, "b"))
    assert status_of(queue, 2) is RunStatus.WAITING
    assert queue.snapshot().state is QueueState.OFF


def test_a_run_added_while_running_gets_run(queue, tmp_path):
    gate = tmp_path / "gate"
    queue.add(gated(tmp_path, "first", gate))
    queue.start()
    wait_status(queue, 1, RunStatus.RUNNING)
    queue.add(run(tmp_path, "late"))
    gate.touch()
    wait_status(queue, 2, RunStatus.DONE)
    assert status_of(queue, 1) is RunStatus.DONE


class FakeExecutor:
    """What the queue sees of a tab's Start training: `is_running()`."""

    running = True

    def is_running(self):
        return self.running


def test_it_waits_for_a_training_started_from_a_tab(queue, tmp_path):
    executor = FakeExecutor()
    queue.watch(executor)
    queue.add(run(tmp_path, "queued"))
    queue.start()
    wait_state(queue, QueueState.WAITING_FOR_OTHER)
    assert status_of(queue, 1) is RunStatus.WAITING
    executor.running = False
    wait_status(queue, 1, RunStatus.DONE)


def test_launch_direct_is_refused_while_a_queued_run_runs(queue, tmp_path):
    gate = tmp_path / "gate"
    launched = []
    queue.add(gated(tmp_path, "first", gate))
    assert queue.launch_direct(lambda: launched.append("idle")) is True
    queue.start()
    wait_status(queue, 1, RunStatus.RUNNING)
    assert queue.launch_direct(lambda: launched.append("busy")) is False
    gate.touch()
    wait_status(queue, 1, RunStatus.DONE)
    assert queue.launch_direct(lambda: launched.append("after")) is True
    assert launched == ["idle", "after"]


def test_launch_direct_alone_is_refused_while_a_watched_executor_runs(queue):
    executor = FakeExecutor()
    queue.watch(executor)
    launched = []
    # A tab's own start does not look at other tabs; work that needs the GPU does.
    assert queue.launch_direct(lambda: launched.append("tab")) is True
    assert queue.launch_direct(lambda: launched.append("alone"), alone=True) is False
    executor.running = False
    assert queue.launch_direct(lambda: launched.append("alone"), alone=True) is True
    assert launched == ["tab", "alone"]


def test_launch_direct_is_refused_while_an_exclusive_executor_runs(queue):
    executor = FakeExecutor()
    queue.watch(executor, exclusive=True)
    launched = []
    assert queue.launch_direct(lambda: launched.append("tab")) is False
    executor.running = False
    assert queue.launch_direct(lambda: launched.append("tab")) is True
    assert launched == ["tab"]


def test_the_same_output_is_refused_while_waiting_or_running(queue, tmp_path):
    first = queue.add(run(tmp_path, "lora"))
    for folder in (
        tmp_path / "out",
        str(tmp_path / "out") + "/",  # a trailing separator
        tmp_path / "sub" / ".." / "out",  # another spelling of the folder
    ):
        with pytest.raises(DuplicateRun) as refused:
            queue.add(run(tmp_path, "lora", folder=folder))
        assert refused.value.existing.number == first.number
    # Another name, or another folder, saves elsewhere.
    queue.add(run(tmp_path, "other"))
    queue.add(run(tmp_path, "lora", folder=tmp_path / "elsewhere"))


def test_the_same_output_is_allowed_once_the_first_is_done(queue, tmp_path):
    queue.add(run(tmp_path, "lora"))
    queue.start()
    wait_status(queue, 1, RunStatus.DONE)
    assert queue.add(run(tmp_path, "lora")).number == 2


def test_remove_drops_a_waiting_run_only(queue, tmp_path):
    gate = tmp_path / "gate"
    queue.add(gated(tmp_path, "first", gate))
    queue.add(run(tmp_path, "second"))
    queue.add(run(tmp_path, "third"))
    queue.start()
    wait_status(queue, 1, RunStatus.RUNNING)
    assert queue.remove(1) is False  # running
    assert queue.remove(2) is True
    assert queue.remove(2) is False  # already gone
    gate.touch()
    wait_status(queue, 3, RunStatus.DONE)
    assert [e.number for e in queue.snapshot().entries] == [1, 3]
    queue.clear_finished()
    assert queue.snapshot().entries == ()


def test_the_version_grows_on_every_change(queue, tmp_path):
    seen = [queue.snapshot().version]

    def grew():
        seen.append(queue.snapshot().version)
        return seen[-1] > seen[-2]

    queue.add(run(tmp_path, "a"))
    assert grew()
    queue.start()
    assert grew()
    wait_state(queue, QueueState.OFF)
    assert grew()
    assert not any(grew() for _ in range(3))  # nothing happens: nothing changes
    queue.clear_finished()
    assert grew()


def test_no_token_reaches_the_snapshot_or_the_log(queue, tmp_path, caplog):
    queue.add(
        run(
            tmp_path,
            "secret",
            ["--huggingface_token", TOKEN],
            "import sys; sys.exit(2)",
        )
    )
    queue.start()
    wait_state(queue, QueueState.OFF)
    assert TOKEN not in repr(queue.snapshot())
    assert TOKEN not in caplog.text


def test_the_queue_and_the_runner_load_without_gradio():
    code = (
        "import sys\n"
        "import kohya_gui.command_runner, kohya_gui_v2.training_queue\n"
        "assert 'gradio' not in sys.modules, 'gradio was imported'\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,  # the exit code is asserted below with stderr
    )
    assert done.returncode == 0, done.stderr
