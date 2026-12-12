"""config.toml defaults in v2: the keys v1 reads fill v2's form.

The v1 side is read from v1 itself: each v1 tab is built with a recording
config that hands every `config.get` a marked value, and the widgets that end
up holding a marked value name the key and the v1 GUI parameter (through the
tab's `FIELD_REGISTRY`). Nothing here is a hand-copied list of v1 keys, so a key
v1 starts to read, or a v2 field that stops taking one, fails a test.
"""

import importlib
import logging

import gradio as gr
import pytest
from gradio.components.base import Component

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui_v2 import config_defaults as cd
from kohya_gui_v2.builder import initial_value
from kohya_gui_v2.config_io import build_run_config, load_config, save_config
from kohya_gui_v2.legacy_import import REGISTRIES, direct_field, import_legacy
from kohya_gui_v2.tab_builder import _with_config_rows, input_set_updates
from kohya_gui_v2.tabs.anima_lllite_tab import anima_lllite_tab
from kohya_gui_v2.tabs.dreambooth_tab import dreambooth_tab
from kohya_gui_v2.tabs.finetune_tab import finetune_tab
from kohya_gui_v2.tabs.leco_tab import leco_tab
from kohya_gui_v2.tabs.lora_tab import lora_tab
from kohya_gui_v2.tabs.textual_inversion_tab import textual_inversion_tab

V1_TABS = {
    "lora": ("kohya_gui.lora_gui", "lora_tab"),
    "dreambooth": ("kohya_gui.dreambooth_gui", "dreambooth_tab"),
    "finetune": ("kohya_gui.finetune_gui", "finetune_tab"),
    "textual_inversion": ("kohya_gui.textual_inversion_gui", "ti_tab"),
    "leco": ("kohya_gui.leco_gui", "leco_tab"),
    "anima_lllite": ("kohya_gui.anima_lllite_gui", "anima_lllite_tab"),
}
V2_TABS = {
    "lora": lora_tab,
    "dreambooth": dreambooth_tab,
    "finetune": finetune_tab,
    "textual_inversion": textual_inversion_tab,
    "leco": leco_tab,
    "anima_lllite": anima_lllite_tab,
}
TAB_NAMES = list(V1_TABS)
# v1 fills Flux's model_prediction_type from `flux1.timestep_sampling` too, a
# copy-paste there (other choices); v2 reads the key for timestep_sampling only.
V1_COPY_PASTE = {("flux1.timestep_sampling", "model_prediction_type")}


class _Marked:
    """A config value that remembers the key it came from."""

    key = None


class _MarkedStr(_Marked, str):
    pass


class _MarkedInt(_Marked, int):
    pass


class _MarkedFloat(_Marked, float):
    pass


class RecordingConfig:
    """What v1's widgets get as `config`: the default of every key, marked."""

    def __init__(self):
        self.defaults = {}
        self.config = {}
        self.allowed_paths = []

    def get(self, key, default=None):
        self.defaults.setdefault(key, default)
        for kind, marked in (
            (str, _MarkedStr),
            (float, _MarkedFloat),
            (int, _MarkedInt),
        ):
            if isinstance(default, kind):
                value = marked(default)
                value.key = key
                return value
        return default


class V1Reads:
    """What one v1 tab does with config.toml: {key: v1 default}, and the GUI
    parameters of the saved settings each key fills."""

    def __init__(self):
        self.defaults = {}
        self.params = {}


@pytest.fixture(scope="module")
def v1_reads():
    reads = {}
    original = Component.__init__
    for tab, (module_name, builder) in V1_TABS.items():
        module = importlib.import_module(module_name)
        recording, bound = RecordingConfig(), []

        def recording_init(self, value=None, **kwargs):
            if isinstance(value, _Marked):
                bound.append((value.key, self))
            return original(self, value, **kwargs)

        Component.__init__ = recording_init
        try:
            with gr.Blocks():
                getattr(module, builder)(headless=True, config=recording)
        finally:
            Component.__init__ = original
        name_of = {id(comp): name for name, comp in module.last_built_field_registry}
        read = V1Reads()
        read.defaults = recording.defaults
        for key, comp in bound:
            if id(comp) in name_of:
                read.params.setdefault(key, set()).add(name_of[id(comp)])
        reads[tab] = read
    return reads


def arch_of(tab):
    return {
        "lora": "sd15",
        "dreambooth": "sd15",
        "finetune": "base",
        "textual_inversion": "sd_v1v2",
        "leco": "sd15",
        "anima_lllite": "anima_lllite",
    }[tab]


def archs_of(tab):
    return list(REGISTRIES[tab]["architecture"].choices)


def v1_fields(tab, key, param, default):
    """The v2 fields v1's `param` fills when config.toml sets `key`."""
    arch = cd.key_arch(tab, key) or arch_of(tab)
    return import_legacy({param: default}, tab, arch).supplied_keys


# --- the v1 side: every key v1 reads is carried or listed ---------------------


@pytest.mark.parametrize("tab", TAB_NAMES)
def test_every_v1_key_is_carried_or_listed(tab, v1_reads):
    read = v1_reads[tab].defaults
    carried = cd._tab_keys(tab)
    missing = [
        key for key in read if key not in carried and (tab, key) not in cd.NOT_CARRIED
    ]
    assert not missing, f"v1 {tab} reads keys v2 neither carries nor lists: {missing}"


@pytest.mark.parametrize("tab", TAB_NAMES)
def test_carried_keys_fill_the_same_setting_as_v1(tab, v1_reads):
    read = v1_reads[tab]
    carried = cd._tab_keys(tab)
    wrong, nothing = [], []
    for key, params in read.params.items():
        if key not in carried:
            continue
        for param in params:
            theirs = v1_fields(tab, key, param, read.defaults[key])
            ours = v1_fields(tab, key, carried[key], read.defaults[key])
            if (key, param) in V1_COPY_PASTE:
                continue
            if ours != theirs:
                wrong.append((key, param, carried[key]))
            if not ours:
                nothing.append(key)
    assert not wrong, f"{tab}: key fills another setting than in v1: {wrong}"
    assert (
        not nothing
    ), f"{tab}: carried but v2 has no field for: {sorted(set(nothing))}"


def test_not_carried_lists_only_keys_v1_reads(v1_reads):
    read = {key for tab_reads in v1_reads.values() for key in tab_reads.defaults}
    stale = sorted({key for _, key in cd.NOT_CARRIED if key not in read})
    assert not stale, f"NOT_CARRIED rows v1 does not read: {stale}"


# --- the v2 side: the value arrives in the field ------------------------------


def probe(spec):
    """A value the field's widget accepts, other than its default."""
    if spec.choices:
        return next(
            (c for c in spec.choices if c not in (spec.default, "")), spec.default
        )
    if spec.widget.value == "checkbox":
        return not spec.default
    if spec.widget.value in ("number", "slider"):
        low = spec.minimum if spec.minimum is not None else 0
        high = spec.maximum if spec.maximum is not None else low + 10
        value = (spec.default or 0) + 1
        return value if low <= value <= high else low + 1
    return f"probe {spec.name}"


def nested(flat):
    out = {}
    for key, value in flat.items():
        section, _, name = key.rpartition(".")
        (out.setdefault(section, {}) if section else out)[name] = value
    return out


def write_config(tmp_path, flat):
    import toml

    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(nested(flat)))
    return KohyaSSGUIConfig(config_file_path=str(path))


# What v2 shows for the keys v1's values go through a conversion for: key ->
# (value in config.toml, {field: value in the v2 form}).
CONVERTED = {
    "advanced.xformers": ("sdpa", {"xformers": False, "sdpa": True}),
    "basic.epoch": (3, {"max_train_epochs": 3}),
    "basic.lr_warmup": (10, {"lr_warmup_steps": 0.1}),
}


@pytest.mark.parametrize("tab", TAB_NAMES)
def test_every_carried_value_reaches_its_v2_field(tab, v1_reads, tmp_path):
    """Each key v1 reads into a saved setting: v2's field for the same setting
    starts with it (on the architecture whose section it is in)."""
    read = v1_reads[tab]
    carried = cd._tab_keys(tab)
    registry = REGISTRIES[tab]
    choices = archs_of(tab)
    wanted, converted = {}, set()
    for key in read.params:
        if key not in carried or not v1_fields(
            tab, key, carried[key], read.defaults[key]
        ):
            continue
        arch = cd.key_arch(tab, key)
        field = direct_field(tab, arch or choices[0], carried[key])
        if field is None:
            converted.add(key)
        else:
            wanted[key] = (
                arch,
                field,
                registry[field].normalize_widget_value(probe(registry[field])),
            )
    # v2 takes the Flux block choice from its LoRA type: nothing to show.
    no_effect = {"flux1.split_mode", "flux1.train_blocks"}
    unexplained = (
        converted
        - no_effect
        - set(CONVERTED)
        - {k for t, k in CONVERTED_BY_TAB if t == tab}
    )
    assert (
        not unexplained
    ), f"{tab}: a converted key has no expected value: {unexplained}"

    probes = {k: probe(registry[f]) for k, (_, f, _) in wanted.items()}

    def reaches(keys):
        """The keys of `keys` whose value is not in the field, with `keys`
        alone in config.toml (a shared key shows on any architecture using it)."""
        flat = {k: probes[k] for k in keys}
        for key in keys:
            flat.update(COUPLED.get(key, {}))
        config = write_config(tmp_path, flat)
        shown = {}
        for arch in choices:
            shown[arch] = cd.config_defaults(config, tab, choices, arch).initial
        failed = []
        for key in keys:
            key_arch, field, expected = wanted[key]
            passes = [key_arch] if key_arch else choices
            if not any(shown[a].get(field) == expected for a in passes):
                failed.append(key)
        return failed

    # All at once; a key another needs (a compile flag, show_timesteps) or one
    # that excludes it (dataset_config) is tried again with its partner only.
    failed = [key for key in reaches(list(wanted)) if key in reaches([key])]
    assert (
        not failed
    ), f"{tab}: config.toml values that do not reach their field: {failed}"


# A key v2 uses only when another is set: the second comes with it, as here.
COUPLED = {
    "advanced.show_timesteps_resolution": {"advanced.show_timesteps": "console"},
    "anima_lllite.show_timesteps_resolution": {
        "anima_lllite.show_timesteps": "console"
    },
    "anima_lllite.min_bucket_reso": {"anima_lllite.enable_bucket": True},
    "anima_lllite.max_bucket_reso": {"anima_lllite.enable_bucket": True},
    **{
        f"anima.{name}": {"anima.compile": True}
        for name in (
            "compile_backend compile_mode compile_dynamic compile_fullgraph "
            "compile_cache_size_limit"
        ).split()
    },
}


# The same, for what only one tab converts.
CONVERTED_BY_TAB = {
    ("finetune", "folders.reg_data_dir"): (
        "/meta",
        {"in_json": "/meta/meta_lat.json"},
    ),
}


@pytest.mark.parametrize("tab_key", sorted(CONVERTED_BY_TAB))
def test_converted_values_of_one_tab(tab_key, tmp_path):
    tab, key = tab_key
    value, expected = CONVERTED_BY_TAB[tab_key]
    config = write_config(tmp_path, {key: value})
    shown = cd.config_defaults(config, tab, archs_of(tab), arch_of(tab)).initial
    assert {name: shown[name] for name in expected} == expected


@pytest.mark.parametrize("key", sorted(CONVERTED))
def test_converted_values(key, tmp_path):
    value, expected = CONVERTED[key]
    config = write_config(tmp_path, {key: value})
    shown = cd.config_defaults(config, "lora", archs_of("lora"), "sd15").initial
    assert {name: shown[name] for name in expected} == expected


# --- the form: defaults, bad values, the example file, switching, saving ------


def build(tab, config):
    with gr.Blocks():
        _, names, comps = V2_TABS[tab](headless=True, config=config)
    return dict(zip(names, comps))


def test_without_config_the_form_is_the_ready_defaults(tmp_path):
    bare = build("lora", None)
    missing_file = build("lora", KohyaSSGUIConfig(str(tmp_path / "none.toml")))
    other_keys = build("lora", write_config(tmp_path, {"wd14_caption.thresh": 0.5}))
    assert {n: c.value for n, c in bare.items()} == {
        n: c.value for n, c in missing_file.items()
    }
    assert {n: c.value for n, c in bare.items()} == {
        n: c.value for n, c in other_keys.items()
    }
    assert bare["learning_rate"].value == REGISTRIES["lora"]["learning_rate"].default


def test_bad_values_warn_once_and_keep_the_default(tmp_path, caplog):
    config = write_config(
        tmp_path,
        {
            "basic.learning_rate": "fast",
            "advanced.loss_type": "nope",
            "folders.output_dir": ["a"],
        },
    )
    with caplog.at_level(logging.WARNING):
        form = build("lora", config)
    spec = REGISTRIES["lora"]
    assert form["learning_rate"].value == spec["learning_rate"].default
    assert form["loss_type"].value == spec["loss_type"].default
    warned = [
        r.getMessage() for r in caplog.records if "config.toml:" in r.getMessage()
    ]
    for key in ("basic.learning_rate", "advanced.loss_type", "folders.output_dir"):
        assert sum(key in m for m in warned) == 1


@pytest.mark.parametrize("tab", TAB_NAMES)
def test_the_example_file_gives_a_sane_form(tab, tmp_path, caplog):
    import shutil

    path = tmp_path / "config.toml"
    shutil.copy("config example.toml", path)
    with caplog.at_level(logging.WARNING):
        form = build(tab, KohyaSSGUIConfig(str(path)))
    assert not [r for r in caplog.records if "config.toml:" in r.getMessage()]
    if tab == "lora":
        assert form["output_dir"].value == "./outputs"
        assert form["seed"].value == 1234


def test_a_config_value_survives_an_architecture_switch(tmp_path):
    config = write_config(
        tmp_path,
        {"basic.max_resolution": "768,768", "flux1.discrete_flow_shift": 2.5},
    )
    shown = cd.config_defaults(config, "lora", archs_of("lora"), "sd15")
    sets = _with_config_rows(
        REGISTRIES["lora"]["architecture"].on_input_set, shown.arch_rows
    )
    targets = sorted({n for row in sets.values() for n in row})
    now = [shown.initial.get(n, REGISTRIES["lora"][n].default) for n in targets]
    updates = dict(zip(targets, input_set_updates(sets, targets, "flux1", "sd15", now)))
    assert "value" not in updates["resolution"]  # config's 768 is kept
    assert updates["discrete_flow_shift"]["value"] == 2.5  # the Flux section's value
    assert (
        "weighting_scheme" in targets
        and updates["weighting_scheme"]["value"] == "uniform"
    )


def test_saving_and_running_use_the_spec_default_not_config_toml(tmp_path):
    registry = REGISTRIES["lora"]
    spec = registry["learning_rate"]
    form = build("lora", write_config(tmp_path, {"basic.learning_rate": 0.0002}))
    assert form["learning_rate"].value == 0.0002
    values = {name: comp.value for name, comp in form.items()}
    run = build_run_config(registry, values, "sd15", "lora")
    assert run["learning_rate"] == 0.0002  # the trainer gets what the form shows
    values["learning_rate"] = spec.default  # the person puts the default back
    path = str(tmp_path / "saved.toml")
    save_config(registry, values, path)
    assert "learning_rate" not in open(path).read()
    assert load_config(registry, path)["learning_rate"] == spec.default


def test_a_scheduler_from_config_shows_its_own_fields(tmp_path):
    plain = build("lora", None)
    form = build(
        "lora", write_config(tmp_path, {"basic.lr_scheduler": "cosine_with_restarts"})
    )
    assert form["lr_scheduler"].value == "cosine_with_restarts"
    assert (
        form["lr_scheduler_num_cycles"].visible
        and not plain["lr_scheduler_num_cycles"].visible
    )
