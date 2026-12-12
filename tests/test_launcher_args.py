import logging

import pytest
from conftest import load_launcher

from kohya_gui import classic_ui, custom_logging

launcher = load_launcher()


def test_do_not_use_shell_is_accepted_and_ignored():
    # Old launch scripts still pass the flag; it must parse and change nothing else.
    parser = launcher.initialize_arg_parser()
    with_flag = vars(parser.parse_args(["--do_not_use_shell"]))
    without = vars(parser.parse_args([]))
    assert with_flag.pop("do_not_use_shell") is True
    assert without.pop("do_not_use_shell") is False
    assert with_flag == without


@pytest.mark.parametrize("argv, classic", [([], False), (["--classic"], True)])
def test_classic_flag_picks_the_gui(argv, classic, monkeypatch):
    opened = []
    monkeypatch.setattr(launcher, "UI", lambda **kw: opened.append("new"))
    monkeypatch.setattr(classic_ui, "UI", lambda **kw: opened.append("classic"))
    launcher.main([*argv, "--headless"])
    assert opened == ["classic" if classic else "new"]


def test_debug_flag_shows_debug_lines(monkeypatch):
    # The logger exists since import, so --debug has to change it afterwards.
    log = custom_logging.setup_logging()
    levels = [handler.level for handler in log.handlers]
    monkeypatch.setattr(launcher, "UI", lambda **kw: None)
    try:
        launcher.main(["--debug"])
        assert log.handlers and all(h.level == logging.DEBUG for h in log.handlers)
    finally:
        for handler, level in zip(log.handlers, levels):
            handler.setLevel(level)
