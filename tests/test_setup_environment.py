"""GH #3295: Windows torch without libuv needs USE_LIBUV=0 in the subprocess env."""

from unittest.mock import patch

from kohya_gui import common_gui


def _env_for(os_name, **environ):
    with (
        patch.dict(common_gui.os.environ, environ, clear=False),
        patch.object(common_gui.os, "name", os_name),
    ):
        return common_gui.setup_environment()


def test_windows_disables_libuv():
    with patch.dict(common_gui.os.environ):
        common_gui.os.environ.pop("USE_LIBUV", None)
        assert _env_for("nt")["USE_LIBUV"] == "0"


def test_windows_keeps_an_explicit_libuv_choice():
    assert _env_for("nt", USE_LIBUV="1")["USE_LIBUV"] == "1"


def test_other_platforms_leave_libuv_alone():
    with patch.dict(common_gui.os.environ):
        common_gui.os.environ.pop("USE_LIBUV", None)
        assert "USE_LIBUV" not in _env_for("posix")


def test_windows_trainers_run_in_utf8_mode():
    with patch.dict(common_gui.os.environ):
        common_gui.os.environ.pop("PYTHONUTF8", None)
        assert _env_for("nt")["PYTHONUTF8"] == "1"
        assert "PYTHONUTF8" not in _env_for("posix")
    assert _env_for("nt", PYTHONUTF8="0")["PYTHONUTF8"] == "0"
