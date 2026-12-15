"""Stop button for the merge and resize tool tabs (GH #2842, part of #2804).

The tabs used to block in ``subprocess.run`` with no process handle, so a long
FLUX merge could only be stopped by killing the GUI. They now run through a
``ToolRunner`` that keeps the handle and can kill the process tree.
"""

import inspect
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr
import psutil

from kohya_gui import (
    convert_lora_comfyui_gui,
    flux_merge_lora_gui,
    lora_post_hoc_ema_gui,
    merge_lora_gui,
    merge_lycoris_gui,
    resize_lora_gui,
    svd_merge_lora_gui,
)
from kohya_gui.command_runner import kill_process_tree
from kohya_gui.class_tool_runner import ToolRunner

SLEEP_CMD = [sys.executable, "-c", "import time; time.sleep(30)"]

TAB_MODULES = [
    convert_lora_comfyui_gui,
    flux_merge_lora_gui,
    lora_post_hoc_ema_gui,
    merge_lora_gui,
    svd_merge_lora_gui,
    resize_lora_gui,
    merge_lycoris_gui,
]

TAB_BUILDERS = {
    convert_lora_comfyui_gui: convert_lora_comfyui_gui.gradio_convert_lora_comfyui_tab,
    flux_merge_lora_gui: flux_merge_lora_gui.GradioFluxMergeLoRaTab,
    lora_post_hoc_ema_gui: lora_post_hoc_ema_gui.gradio_lora_post_hoc_ema_tab,
    merge_lora_gui: merge_lora_gui.GradioMergeLoRaTab,
    svd_merge_lora_gui: svd_merge_lora_gui.gradio_svd_merge_lora_tab,
    resize_lora_gui: resize_lora_gui.gradio_resize_lora_tab,
    merge_lycoris_gui: merge_lycoris_gui.gradio_merge_lycoris_tab,
}


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class StartsRunner:
    """Mixin: start a command on a runner in a thread."""

    def _start(self, runner, cmd):
        result = {}

        def target():
            result["code"] = runner.run(cmd, env=os.environ.copy())

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        self.assertTrue(wait_until(lambda: runner.is_running()), "did not start")
        return thread, result


class TestToolRunnerRealProcess(StartsRunner, unittest.TestCase):
    def test_stop_kills_the_process_and_reports_stopped(self):
        runner = ToolRunner()
        thread, result = self._start(runner, SLEEP_CMD)
        pid = runner.process.pid

        started = time.monotonic()
        runner.stop()
        thread.join(timeout=10)

        self.assertFalse(thread.is_alive(), "run() did not return after stop()")
        self.assertLess(time.monotonic() - started, 10)
        self.assertNotEqual(result["code"], 0)
        self.assertTrue(runner.stopped)
        self.assertFalse(runner.is_running())
        self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).is_running())

    def test_stop_kills_child_processes_too(self):
        runner = ToolRunner()
        spawner = textwrap.dedent("""
            import subprocess, sys, time
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            print(child.pid, flush=True)
            time.sleep(30)
            """)
        with tempfile.NamedTemporaryFile(delete=False) as pid_file:
            pass
        self.addCleanup(os.unlink, pid_file.name)
        spawner = spawner.replace(
            "print(child.pid, flush=True)",
            f"open({pid_file.name!r}, 'w').write(str(child.pid))",
        )
        thread, _ = self._start(runner, [sys.executable, "-c", spawner])
        self.assertTrue(
            wait_until(lambda: os.path.getsize(pid_file.name) > 0), "no child pid"
        )
        with open(pid_file.name) as f:
            child_pid = int(f.read())

        runner.stop()
        thread.join(timeout=10)

        self.assertTrue(wait_until(lambda: not psutil.pid_exists(child_pid), 5))

    def test_natural_exit_is_not_stopped(self):
        runner = ToolRunner()
        code = runner.run([sys.executable, "-c", "pass"], env=os.environ.copy())
        self.assertEqual(code, 0)
        self.assertFalse(runner.stopped)

    def test_failed_exit_code_is_returned(self):
        runner = ToolRunner()
        code = runner.run(
            [sys.executable, "-c", "import sys; sys.exit(3)"], env=os.environ.copy()
        )
        self.assertEqual(code, 3)
        self.assertFalse(runner.stopped)

    def test_stop_with_nothing_running_is_harmless(self):
        runner = ToolRunner()
        runner.stop()
        self.assertFalse(runner.stopped)
        code = runner.run([sys.executable, "-c", "pass"], env=os.environ.copy())
        self.assertEqual(code, 0)

    def test_nothing_is_left_running_when_stop_returns(self):
        # Otherwise a job started right after Stop still sees the killed one
        # alive, keeps its stopped flag and is reported as "Stopped".
        runner = ToolRunner()
        thread, _ = self._start(runner, SLEEP_CMD)
        kill = kill_process_tree

        def slow_kill(pid):
            threading.Timer(0.3, kill, [pid]).start()
            return True

        with patch("kohya_gui.class_tool_runner.kill_process_tree", slow_kill):
            runner.stop()
        self.assertFalse(runner.is_running())
        runner.run([sys.executable, "-c", "pass"], env=os.environ.copy())
        self.assertFalse(runner.stopped)
        thread.join(timeout=10)

    def test_new_run_clears_the_stopped_flag(self):
        runner = ToolRunner()
        thread, _ = self._start(runner, SLEEP_CMD)
        runner.stop()
        thread.join(timeout=10)
        self.assertTrue(runner.stopped)
        runner.run([sys.executable, "-c", "pass"], env=os.environ.copy())
        self.assertFalse(runner.stopped)


class TestToolRunnerOverlapAndStopRace(StartsRunner, unittest.TestCase):
    """One module-level runner serves two LoRATools instances (GH #3654 review)."""

    def test_stop_kills_every_process_the_runner_started(self):
        runner = ToolRunner()
        first, _ = self._start(runner, SLEEP_CMD)
        first_pid = runner.process.pid
        second, _ = self._start(runner, SLEEP_CMD)
        self.assertTrue(wait_until(lambda: runner.process.pid != first_pid))
        second_pid = runner.process.pid
        self.assertNotEqual(first_pid, second_pid)

        runner.stop()
        first.join(timeout=10)
        second.join(timeout=10)

        self.assertFalse(first.is_alive() or second.is_alive())
        for pid in (first_pid, second_pid):
            self.assertFalse(
                psutil.pid_exists(pid) and psutil.Process(pid).is_running()
            )
        self.assertFalse(runner.is_running())

    def test_stopped_flag_is_set_before_the_process_dies(self):
        runner = ToolRunner()
        thread, _ = self._start(runner, SLEEP_CMD)
        seen = {}
        real_kill = kill_process_tree

        def kill_and_look(pid):
            seen["stopped_when_killing"] = runner.stopped
            return real_kill(pid)

        with patch("kohya_gui.class_tool_runner.kill_process_tree", kill_and_look):
            runner.stop()
        thread.join(timeout=10)
        self.assertTrue(seen["stopped_when_killing"])

    def _stop_and_report_once(self):
        runner = ToolRunner()
        log = MagicMock()
        thread, result = self._start(runner, SLEEP_CMD)

        def waiter():
            thread.join()
            runner.report(log, result["code"], "merging")

        reporter = threading.Thread(target=waiter)
        reporter.start()
        runner.stop()
        reporter.join(timeout=10)
        return log

    def test_stopped_run_is_logged_as_stopped_not_failed(self):
        for _ in range(10):
            log = self._stop_and_report_once()
            log.error.assert_not_called()
            log.info.assert_called_with("Stopped merging.")

    def test_failed_kill_does_not_leave_the_stopped_flag_set(self):
        runner = ToolRunner()
        thread, _ = self._start(runner, SLEEP_CMD)
        with patch("kohya_gui.class_tool_runner.kill_process_tree", return_value=False):
            runner.stop()
        self.assertFalse(runner.stopped)
        runner.stop()
        thread.join(timeout=10)
        self.assertTrue(runner.stopped)


class TestToolRunnerReport(unittest.TestCase):
    def _report(self, returncode, stopped):
        runner = ToolRunner()
        runner.stopped = stopped
        mock_log = MagicMock()
        runner.report(mock_log, returncode, "merging")
        info = [str(c.args[0]) for c in mock_log.info.call_args_list]
        error = [str(c.args[0]) for c in mock_log.error.call_args_list]
        return info, error

    def test_success_logs_done(self):
        info, error = self._report(0, stopped=False)
        self.assertEqual(info, ["Done merging..."])
        self.assertEqual(error, [])

    def test_failure_logs_error_with_exit_code(self):
        info, error = self._report(2, stopped=False)
        self.assertEqual(info, [])
        self.assertEqual(len(error), 1)
        self.assertIn("exit code 2", error[0])

    def test_stopped_logs_stopped_not_done(self):
        info, error = self._report(-9, stopped=True)
        self.assertEqual(error, [])
        self.assertEqual(len(info), 1)
        self.assertIn("stopped", info[0].lower())
        self.assertNotIn("Done", info[0])


class TestTabsUseTheRunner(unittest.TestCase):
    def test_no_tab_calls_subprocess_run(self):
        for module in TAB_MODULES:
            with self.subTest(module=module.__name__):
                self.assertNotIn("subprocess.run", inspect.getsource(module))

    def test_each_tab_has_its_own_runner(self):
        runners = [m.runner for m in TAB_MODULES]
        for runner in runners:
            self.assertIsInstance(runner, ToolRunner)
        self.assertEqual(len({id(r) for r in runners}), len(runners))

    def test_each_tab_exposes_a_stop_button_wired_to_its_runner(self):
        for module in TAB_MODULES:
            with self.subTest(module=module.__name__):
                with gr.Blocks() as blocks:
                    TAB_BUILDERS[module]()
                stops = [
                    b
                    for b in blocks.blocks.values()
                    if isinstance(b, gr.Button) and b.value == "Stop"
                ]
                self.assertEqual(len(stops), 1)
                wired = [
                    fn.fn
                    for fn in blocks.fns.values()
                    if (stops[0]._id, "click") in fn.targets
                ]
                self.assertEqual(wired, [module.runner.stop])


class TestStopWhileHandlerBlocks(unittest.TestCase):
    """A blocking handler and a Stop click must run at the same time through
    Gradio's queue, as the training tabs' Stop button does."""

    def test_stop_click_interrupts_a_running_resize(self):
        from gradio_client import Client

        scripts = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scripts, True)
        script_dir = os.path.join(scripts, "sd-scripts", "networks")
        os.makedirs(script_dir)
        with open(os.path.join(script_dir, "resize_lora.py"), "w") as f:
            f.write("import time\ntime.sleep(60)\n")
        model = os.path.join(scripts, "in.safetensors")
        open(model, "w").close()

        # The handler runs later on the server's thread: keep the patches
        # until the test ends.
        for patcher in (
            patch.object(resize_lora_gui, "scriptdir", scripts),
            patch.object(resize_lora_gui, "PYTHON", sys.executable),
            patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        with gr.Blocks() as blocks:
            resize_lora_gui.gradio_resize_lora_tab(headless=True)
        run_fn = next(
            i for i, f in blocks.fns.items() if f.fn is resize_lora_gui.resize_lora
        )
        stop_fn = next(
            i for i, f in blocks.fns.items() if f.fn == resize_lora_gui.runner.stop
        )
        blocks.queue()
        blocks.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
        self.addCleanup(blocks.close)

        client = Client(blocks.local_url, verbose=False)
        job = client.submit(
            model,
            4,
            os.path.join(scripts, "out.safetensors"),
            "fp16",
            "cpu",
            "None",
            "0.9",
            False,
            2,
            fn_index=run_fn,
        )
        self.assertTrue(
            wait_until(resize_lora_gui.runner.is_running, 20), "resize never started"
        )
        pid = resize_lora_gui.runner.process.pid

        started = time.monotonic()
        client.submit(fn_index=stop_fn).result(timeout=15)
        job.result(timeout=15)

        self.assertLess(time.monotonic() - started, 15)
        self.assertTrue(resize_lora_gui.runner.stopped)
        # The runner is module state: leave it as other tests expect it.
        self.addCleanup(setattr, resize_lora_gui.runner, "stopped", False)
        self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).is_running())


if __name__ == "__main__":
    unittest.main()
