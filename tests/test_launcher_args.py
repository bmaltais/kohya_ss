import importlib.util
import os
import sys

# kohya_gui.py shares its name with the kohya_gui/ package, so load it by path.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
_spec = importlib.util.spec_from_file_location(
    "kohya_gui_launcher", os.path.join(_repo_root, "kohya_gui.py")
)
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


def test_do_not_use_shell_is_accepted_and_ignored():
    # Old launch scripts still pass the flag; it must parse and change nothing else.
    parser = launcher.initialize_arg_parser()
    with_flag = vars(parser.parse_args(["--do_not_use_shell"]))
    without = vars(parser.parse_args([]))
    assert with_flag.pop("do_not_use_shell") is True
    assert without.pop("do_not_use_shell") is False
    assert with_flag == without
