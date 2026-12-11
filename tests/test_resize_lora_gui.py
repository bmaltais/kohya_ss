"""Regression tests for GH issue #3529: expose --svd_lowrank_niter in the
Resize LoRA tab.
"""

import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from kohya_gui import resize_lora_gui


class TestResizeLoraSvdLowrankNiter(unittest.TestCase):
    def setUp(self):
        self.model_file = tempfile.NamedTemporaryFile(
            suffix=".safetensors", delete=False
        )
        self.model_file.close()
        self.addCleanup(os.unlink, self.model_file.name)

    def _run_and_capture_cmd(self, svd_lowrank_niter):
        with patch.object(resize_lora_gui.subprocess, "run") as mock_run:
            resize_lora_gui.resize_lora(
                model=self.model_file.name,
                new_rank=4,
                save_to=os.path.join(tempfile.gettempdir(), "out.safetensors"),
                save_precision="fp16",
                device="cpu",
                dynamic_method="None",
                dynamic_param="0.9",
                verbose=False,
                svd_lowrank_niter=svd_lowrank_niter,
            )
        self.assertTrue(mock_run.called)
        return mock_run.call_args[0][0]

    def test_includes_flag_with_given_value(self):
        run_cmd = self._run_and_capture_cmd(5)
        self.assertIn("--svd_lowrank_niter", run_cmd)
        idx = run_cmd.index("--svd_lowrank_niter")
        self.assertEqual(run_cmd[idx + 1], "5")

    def test_default_matches_backend_default(self):
        run_cmd = self._run_and_capture_cmd(2)
        idx = run_cmd.index("--svd_lowrank_niter")
        self.assertEqual(run_cmd[idx + 1], "2")

    def test_omits_flag_when_none(self):
        run_cmd = self._run_and_capture_cmd(None)
        self.assertNotIn("--svd_lowrank_niter", run_cmd)


class TestResizeLoraSaveToAndExitCode(unittest.TestCase):
    """GH issue #2804: an empty save path must not reach the script, and a
    failing script must not be reported as success."""

    def setUp(self):
        self.model_file = tempfile.NamedTemporaryFile(
            suffix=".safetensors", delete=False
        )
        self.model_file.close()
        self.addCleanup(os.unlink, self.model_file.name)

    def _resize(self, save_to, returncode=0):
        with (
            patch.object(resize_lora_gui.subprocess, "run") as mock_run,
            patch.object(resize_lora_gui, "log") as mock_log,
        ):
            mock_run.return_value = MagicMock(returncode=returncode)
            resize_lora_gui.resize_lora(
                model=self.model_file.name,
                new_rank=4,
                save_to=save_to,
                save_precision="fp16",
                device="cpu",
                dynamic_method="None",
                dynamic_param="0.9",
                verbose=False,
                svd_lowrank_niter=2,
            )
        return mock_run, mock_log

    def _messages(self, mock_log):
        return [
            str(c.args[0])
            for c in mock_log.info.call_args_list + mock_log.error.call_args_list
        ]

    def test_empty_save_to_does_not_run_script(self):
        for save_to in ("", "   ", None):
            with self.subTest(save_to=save_to):
                mock_run, mock_log = self._resize(save_to)
                mock_run.assert_not_called()
                self.assertFalse(
                    any("Done resizing" in m for m in self._messages(mock_log))
                )

    def test_save_to_is_stripped(self):
        mock_run, _ = self._resize("  out  ")
        run_cmd = mock_run.call_args[0][0]
        self.assertEqual(run_cmd[run_cmd.index("--save_to") + 1], "out.safetensors")

    def test_success_logs_done(self):
        _, mock_log = self._resize("out.safetensors", returncode=0)
        self.assertTrue(any("Done resizing" in m for m in self._messages(mock_log)))
        mock_log.error.assert_not_called()

    def test_failed_script_logs_error_not_done(self):
        _, mock_log = self._resize("out.safetensors", returncode=1)
        self.assertFalse(any("Done resizing" in m for m in self._messages(mock_log)))
        mock_log.error.assert_called_once()


if __name__ == "__main__":
    unittest.main()
