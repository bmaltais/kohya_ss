"""Every TOML file the GUI writes reads back as written. The `toml` package's
own writer breaks a backslash followed by `x`, so a Windows path like
`C:\\xampp` made a file its reader refuses."""

import pytest
import toml

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.common_gui import write_toml_config

DATA = {
    "path": 'C:\\xampp\\new "ünï"\\x1',
    "paths": ["C:\\x", "/tmp/a b"],
    "number": 0.0001,
    "flag": True,
    "section": {"dir": "D:\\xyz\tend\n"},
}


@pytest.mark.parametrize(
    "write",
    [
        lambda path: write_toml_config(path, DATA, headless=True),
        lambda path: KohyaSSGUIConfig(path).save_config(DATA, path),
    ],
    ids=["run settings", "config.toml"],
)
def test_a_written_file_reads_back_the_same(write, tmp_path):
    path = str(tmp_path / "out.toml")
    write(path)
    assert toml.load(path) == DATA
