"""Regression tests for GH #3043 (negative LoRA merge ratios) and #2983 (a
selected LoRA left at ratio 0 does nothing).
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr

from kohya_gui import (
    common_gui,
    flux_merge_lora_gui,
    merge_lora_gui,
    merge_lycoris_gui,
    svd_merge_lora_gui,
)
from kohya_gui.class_tool_runner import ToolRunner


def ratio_sliders(build):
    """Build a tab inside gr.Blocks and return its merge ratio sliders."""
    with gr.Blocks() as blocks:
        tab = build()
    sliders = [
        b
        for b in blocks.blocks.values()
        if isinstance(b, gr.Slider) and "merge ratio" in b.label.lower()
    ]
    return tab, sliders


class TestRatioSlidersAllowNegative(unittest.TestCase):
    def _check(self, build, count, maximum):
        _, sliders = ratio_sliders(build)
        self.assertEqual(len(sliders), count)
        for slider in sliders:
            self.assertEqual(slider.maximum, maximum)
            self.assertEqual(slider.minimum, -maximum, slider.label)

    def test_merge_lora(self):
        self._check(merge_lora_gui.GradioMergeLoRaTab, 4, 1)

    def test_flux_merge_lora(self):
        self._check(flux_merge_lora_gui.GradioFluxMergeLoRaTab, 4, 2)

    def test_svd_merge_lora(self):
        self._check(svd_merge_lora_gui.gradio_svd_merge_lora_tab, 4, 1)

    def test_merge_lycoris(self):
        self._check(merge_lycoris_gui.gradio_merge_lycoris_tab, 1, 1)


class MergeTestCase(unittest.TestCase):
    def setUp(self):
        self.files = []
        for _ in range(2):
            f = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
            f.close()
            self.addCleanup(os.unlink, f.name)
            self.files.append(f.name)
        self.save_to = os.path.join(tempfile.gettempdir(), "kohya-3043-missing.pt")


class TestSvdMergeRatios(MergeTestCase):
    def _run(self, ratio_a, ratio_b, ratio_c=0.0, ratio_d=0.0):
        with patch.object(ToolRunner, "run", return_value=0) as mock_run:
            svd_merge_lora_gui.svd_merge_lora(
                self.files[0],
                self.files[1],
                "",
                "",
                ratio_a,
                ratio_b,
                ratio_c,
                ratio_d,
                self.save_to,
                "float",
                "float",
                8,
                8,
                "cpu",
            )
        return mock_run

    def test_zero_sum_ratios_pass_unchanged(self):
        mock_run = self._run(0.5, -0.5)
        cmd = mock_run.call_args[0][0]
        idx = cmd.index("--ratios")
        self.assertEqual(cmd[idx + 1 : idx + 3], ["0.5", "-0.5"])

    def test_negative_sum_keeps_signs(self):
        cmd = self._run(-0.25, -0.5).call_args[0][0]
        idx = cmd.index("--ratios")
        self.assertEqual(cmd[idx + 1 : idx + 3], ["-0.25", "-0.5"])

    def test_mixed_signs_pass_unchanged(self):
        cmd = self._run(1.0, -0.5).call_args[0][0]
        idx = cmd.index("--ratios")
        self.assertEqual(cmd[idx + 1 : idx + 3], ["1.0", "-0.5"])

    def test_positive_sum_is_still_normalised(self):
        cmd = self._run(1.0, 1.0).call_args[0][0]
        idx = cmd.index("--ratios")
        self.assertEqual(cmd[idx + 1 : idx + 3], ["0.5", "0.5"])

    def test_all_zero_ratios_do_not_run(self):
        mock_run = self._run(0.0, 0.0)
        mock_run.assert_not_called()


class TestZeroRatioWarning(MergeTestCase):
    def _warnings(self, call):
        with (
            patch.object(common_gui, "log") as mock_log,
            patch.object(ToolRunner, "run", return_value=0),
        ):
            call()
        return [c.args[0] for c in mock_log.warning.call_args_list]

    def test_svd_warns_for_selected_lora_at_zero(self):
        def call():
            svd_merge_lora_gui.svd_merge_lora(
                self.files[0],
                self.files[1],
                "",
                "",
                0.0,
                1.0,
                0.0,
                0.0,
                self.save_to,
                "float",
                "float",
                8,
                8,
                "cpu",
            )

        messages = self._warnings(call)
        self.assertEqual(len(messages), 1)
        self.assertIn("A", messages[0])
        self.assertIn("no effect", messages[0])

    def test_merge_lora_warns_for_selected_lora_at_zero(self):
        tab = merge_lora_gui.GradioMergeLoRaTab.__new__(
            merge_lora_gui.GradioMergeLoRaTab
        )

        def call():
            tab.merge_lora(
                "",
                False,
                self.files[0],
                self.files[1],
                "",
                "",
                0.5,
                0.0,
                0.0,
                0.0,
                self.save_to,
                "float",
                "fp16",
            )

        messages = self._warnings(call)
        self.assertEqual(len(messages), 1)
        self.assertIn("B", messages[0])

    def test_flux_merge_warns_for_selected_lora_at_zero(self):
        tab = flux_merge_lora_gui.GradioFluxMergeLoRaTab.__new__(
            flux_merge_lora_gui.GradioFluxMergeLoRaTab
        )

        def call():
            tab.merge_flux_lora(
                "",
                self.files[0],
                self.files[1],
                "",
                "",
                0.0,
                0.5,
                0.0,
                0.0,
                self.save_to,
                "float",
                "fp16",
                "cpu",
                "cpu",
                False,
                False,
                False,
                False,
            )

        messages = self._warnings(call)
        self.assertEqual(len(messages), 1)
        self.assertIn("A", messages[0])

    def test_no_warning_when_ratio_set_or_lora_empty(self):
        def call():
            svd_merge_lora_gui.svd_merge_lora(
                self.files[0],
                "",
                "",
                "",
                1.0,
                0.0,
                0.0,
                0.0,
                self.save_to,
                "float",
                "float",
                8,
                8,
                "cpu",
            )

        self.assertEqual(self._warnings(call), [])


if __name__ == "__main__":
    unittest.main()
