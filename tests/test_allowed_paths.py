import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from conftest import load_launcher

from kohya_gui import classic_ui

GUIS = (load_launcher(), classic_ui)


class TestAllowedPaths(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_dir_path = Path(self.temp_dir.name)

        self.allowed_path = self.temp_dir.name.replace("\\", "/")
        self.config_file = self.temp_dir_path / "config.toml"
        with open(self.config_file, "w") as f:
            f.write(f"""
[server]
allowed_paths = ["{self.allowed_path}"]
""")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_allowed_paths_forwarded_to_launch(self):
        for gui in GUIS:
            with self.subTest(gui=gui.__name__):
                self._check(gui)

    def _check(self, gui):
        mock_ui_interface = MagicMock()
        # Gradio 6: initialize_ui_interface returns (Blocks, shell_params).
        shell_params = {"css": "", "head": "", "theme": MagicMock()}
        with patch.object(
            gui,
            "initialize_ui_interface",
            return_value=(mock_ui_interface, shell_params),
        ):
            gui.UI(config=str(self.config_file), headless=True)

        mock_ui_interface.launch.assert_called_once()
        launch_kwargs = mock_ui_interface.launch.call_args.kwargs
        self.assertIn("allowed_paths", launch_kwargs)
        self.assertEqual(launch_kwargs["allowed_paths"], [self.allowed_path])
        # Shell params (css/head/theme) must also reach launch() on Gradio 6.
        self.assertIn("css", launch_kwargs)
        self.assertIn("head", launch_kwargs)
        self.assertIn("theme", launch_kwargs)


if __name__ == "__main__":
    unittest.main()
