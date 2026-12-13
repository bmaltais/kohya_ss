"""LeCo and Anima LLLite: v1's Accelerate launch section sets `--dynamo_backend`
for them, so v2 must too (their trainers do not declare it, so it is a launcher
flag only, never in the run TOML)."""

import pytest
from smoke import commands
from smoke.matrix import CASES
from test_v2_smoke_commands import merged_fields, split_argv

from kohya_gui_v2.legacy_import import REGISTRIES


@pytest.mark.parametrize("tab", ["leco", "anima_lllite"])
def test_the_tab_has_the_dynamo_backend_field(tab):
    spec = REGISTRIES[tab]["dynamo_backend"]
    assert spec.gui_only and spec.default == "no"
    assert {"no", "inductor", "eager"} <= set(spec.choices)
    assert spec.group == "accelerate_launch"


def test_leco_sends_it_to_accelerate_as_v1_does(tmp_path):
    case = next(c for c in CASES if c.id == "sd15-leco")
    fields = {**merged_fields(case, tmp_path), "dynamo_backend": "inductor"}
    v1_cmd, _ = commands.v1_argv("leco", fields, "accelerate")
    v2_cmd, v2_toml = commands.v2_argv("leco", fields, "accelerate")
    assert split_argv(v2_cmd)[0] == split_argv(v1_cmd)[0]
    assert split_argv(v2_cmd)[0]["--dynamo_backend"] == "inductor"
    assert "dynamo_backend" not in v2_toml
