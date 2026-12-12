"""W6: the v2 launcher matches the v1 launcher (flags, auth, exposure warning, proxy, tabs)."""

import importlib.util
import logging
import os
import sys

import pytest

from kohya_gui import launcher_common

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)


def _load_launcher(name, filename):
    # The launchers share a name with their packages, so load them by path.
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_repo_root, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _load_launcher("kohya_gui_launcher_v1", "kohya_gui.py")
v2 = _load_launcher("kohya_gui_launcher_v2", "kohya_gui_v2.py")

V1_FLAGS = [
    "--config",
    "--debug",
    "--listen",
    "--username",
    "--password",
    "--server_port",
    "--inbrowser",
    "--share",
    "--headless",
    "--language",
    "--do_not_use_shell",
    "--do_not_share",
    "--root_path",
]


def _flags(parser):
    return {opt for action in parser._actions for opt in action.option_strings}


def _signature(parser):
    return {
        action.dest: (action.option_strings, action.default, action.type)
        for action in parser._actions
        if action.dest != "help"
    }


def test_v2_parser_accepts_every_v1_flag_with_the_same_meaning():
    p1, p2 = v1.initialize_arg_parser(), v2.initialize_arg_parser()
    assert set(V1_FLAGS) <= _flags(p2)
    assert _signature(p1) == _signature(p2)
    argv = [
        "--username=u",
        "--password=p",
        "--listen=0.0.0.0",
        "--server_port=7861",
        "--do_not_share",
        "--root_path=/kohya_ss",
        "--language=fr",
        "--do_not_use_shell",
        "--headless",
    ]
    assert vars(p1.parse_args(argv)) == vars(p2.parse_args(argv))
    parsed = vars(p2.parse_args(argv))
    assert parsed["username"] == "u" and parsed["root_path"] == "/kohya_ss"


def test_both_launchers_share_one_parser_and_one_launch_path():
    assert v1.initialize_arg_parser is launcher_common.initialize_arg_parser
    assert v2.initialize_arg_parser is launcher_common.initialize_arg_parser
    assert v1.launch_ui is v2.launch_ui is launcher_common.launch_ui
    assert v1.build_launch_params is v2.build_launch_params


def test_launch_params_carry_auth_root_path_and_do_not_share():
    parser = v2.initialize_arg_parser()
    kwargs = vars(
        parser.parse_args(
            [
                "--username=u",
                "--password=p",
                "--share",
                "--do_not_share",
                "--root_path=/k",
                "--server_port=7000",
            ]
        )
    )
    params = launcher_common.build_launch_params(kwargs, ["/x"], {"css": "c"})
    assert params["auth"] == ("u", "p")
    assert params["share"] is False
    assert params["root_path"] == "/k"
    assert params["server_port"] == 7000
    assert params["allowed_paths"] == ["/x"]
    assert params["css"] == "c"
    # One credential alone is not auth.
    kwargs["password"] = ""
    assert "auth" not in launcher_common.build_launch_params(kwargs, [], {})


@pytest.fixture
def warnings_logged(caplog):
    caplog.set_level(logging.WARNING)

    def exposure_warned():
        return any(
            launcher_common.EXPOSURE_WARNING in r.getMessage() for r in caplog.records
        )

    return exposure_warned


@pytest.mark.parametrize(
    "argv, warns",
    [
        ([], False),
        (["--listen=localhost"], False),
        (["--listen=::1"], False),
        (["--listen=0.0.0.0"], True),
        (["--listen=192.168.1.5"], True),
        (["--share"], True),
        (["--share", "--do_not_share"], False),
        (["--listen=0.0.0.0", "--username=u", "--password=p"], False),
        (["--share", "--username=u", "--password=p"], False),
        # a username without a password is no authentication
        (["--listen=0.0.0.0", "--username=u"], True),
    ],
)
def test_exposure_warning_matches_v1(argv, warns, warnings_logged):
    kwargs = vars(v2.initialize_arg_parser().parse_args(argv))
    params = launcher_common.build_launch_params(kwargs, [], {})
    launcher_common.warn_if_exposed(params)
    assert warnings_logged() is warns


@pytest.fixture
def captured_launch(monkeypatch, tmp_path):
    """Run `v2.UI(...)` with the server launch and global gradio patches stubbed."""
    import gradio as gr
    from gradio import networking

    launched = {}
    # launch_ui replaces this; teardown restores Gradio's own check.
    monkeypatch.setattr(networking, "url_ok", networking.url_ok)
    monkeypatch.setattr(
        gr.Blocks, "launch", lambda self, **kw: launched.update(kw) or launched
    )
    monkeypatch.setattr(
        launcher_common, "install_offline_template_patches", lambda: None
    )
    monkeypatch.setattr(launcher_common, "add_javascript", lambda language: None)
    monkeypatch.chdir(_repo_root)
    monkeypatch.setattr(v2, "log", launcher_common.log, raising=False)
    # launch_ui edits these when a proxy variable is set; teardown restores them.
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, os.environ.get(var, ""))

    def run(*argv):
        launched.clear()
        kwargs = vars(v2.initialize_arg_parser().parse_args(argv))
        kwargs["config"] = str(tmp_path / "missing.toml")
        v2.UI(**kwargs)
        return dict(launched)

    return run


def test_v2_ui_warns_on_exposure_without_auth(captured_launch, warnings_logged):
    params = captured_launch("--headless", "--listen=0.0.0.0")
    assert params["server_name"] == "0.0.0.0"
    assert "auth" not in params
    assert warnings_logged()


def test_v2_ui_with_auth_passes_credentials_and_does_not_warn(
    captured_launch, warnings_logged
):
    params = captured_launch(
        "--headless", "--listen=0.0.0.0", "--username=u", "--password=p"
    )
    assert params["auth"] == ("u", "p")
    assert not warnings_logged()


def test_v2_ui_keeps_local_hosts_off_the_proxy(captured_launch, monkeypatch):
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, "")  # registered, so teardown restores the original
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    import gradio as gr

    seen = {}
    monkeypatch.setattr(
        gr.Blocks,
        "launch",
        lambda self, **kw: seen.update(no_proxy=os.environ["NO_PROXY"]),
    )
    captured_launch("--headless", "--listen=192.168.1.5")
    # The bypass holds while launch() starts the server, then the user's own
    # (here empty) NO_PROXY comes back.
    assert {"localhost", "127.0.0.1", "192.168.1.5"} <= set(seen["no_proxy"].split(","))
    assert os.environ["NO_PROXY"] == ""


def test_v2_ui_recommends_headless_without_display(
    captured_launch, caplog, monkeypatch
):
    from kohya_gui.common_gui import HEADLESS_RECOMMENDATION_MESSAGE

    monkeypatch.setattr(launcher_common, "should_recommend_headless", lambda h: True)
    caplog.set_level(logging.WARNING)
    captured_launch()
    assert any(
        HEADLESS_RECOMMENDATION_MESSAGE in r.getMessage() for r in caplog.records
    )


def test_v2_ui_has_settings_and_about_tabs(tmp_path):
    import gradio as gr

    from kohya_gui.class_gui_config import KohyaSSGUIConfig

    config = KohyaSSGUIConfig(config_file_path=str(tmp_path / "missing.toml"))
    ui, _ = v2.initialize_ui_interface(
        config, "v-test", headless=True, readme_content="# Readme text"
    )
    labels = [
        c["props"].get("label")
        for c in ui.get_config_file()["components"]
        if c["type"] == "tabitem"
    ]
    assert "Settings" in labels and "About" in labels and "README" in labels
    assert isinstance(ui, gr.Blocks)
    texts = [
        c["props"].get("value")
        for c in ui.get_config_file()["components"]
        if c["type"] == "markdown"
    ]
    assert "kohya_ss GUI release v-test" in texts
    assert "# Readme text" in texts
