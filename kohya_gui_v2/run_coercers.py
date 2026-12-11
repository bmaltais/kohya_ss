"""Run-config coercions that make v2 write what v1 writes for a trainer key.

`tabs/*_fields_generated.py` is machine-written, so a key whose run-TOML value
needs more than a type cast gets its `to_run_toml` here, applied by the
hand-written `tabs/*_fields.py` (like `arch_scope.scope_archs`). The run config
only: the saved config keeps the widget value, and the raw value still feeds
the accelerate launch flags.
"""

from dataclasses import replace
from typing import Iterable

from kohya_gui.common_gui import max_token_length_arg


def _max_token_length_to_run_toml(value):
    """v1 omits 75: sd-scripts takes None, 150 or 225, and a written 75 would
    take its long-prompt path (v1 430ef5bd)."""
    return None if value in (None, "") else max_token_length_arg(value)


def _dynamo_backend_to_run_toml(value):
    """v1 omits "no": it is accelerate's value, not a choice of the sd-scripts
    parser, and sd-scripts reads the key only with --torch_compile (v1
    f993149e). `accelerate launch` still gets it from the launch flags."""
    return None if value in (None, "", "no") else value


_TO_RUN_TOML = {
    "max_token_length": _max_token_length_to_run_toml,
    "dynamo_backend": _dynamo_backend_to_run_toml,
}


def with_v1_run_coercers(specs: Iterable) -> list:
    """`specs` with the `to_run_toml` of each field named in `_TO_RUN_TOML` replaced."""
    return [
        replace(s, to_run_toml=_TO_RUN_TOML[s.name]) if s.name in _TO_RUN_TOML else s
        for s in specs
    ]
