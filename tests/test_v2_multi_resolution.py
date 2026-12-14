"""Extra resolutions (#2723): the same images at several sizes, through a
dataset config file the run writes beside its TOML.

Pure parsing and building need no sd-scripts; the dataset files are checked
against sd-scripts' own folder reader and its `ConfigSanitizer` +
`BlueprintGenerator`, fed with each tab's own run TOML as the argparse fallback.
"""

import importlib
import sys
from pathlib import Path

import pytest
import toml
from PIL import Image

from kohya_gui_v2.config_io import load_config, save_config
from kohya_gui_v2.multi_resolution import (
    MultiResolutionError,
    dataset_config,
    parse_extra_resolutions,
    training_sizes,
)
from kohya_gui_v2.run_preparation import RunNotReady, prepare_run, write_run_toml
from kohya_gui_v2.tabs import (
    anima_lllite_tab,
    dreambooth_tab,
    finetune_tab,
    lora_tab,
    textual_inversion_tab,
)
from kohya_gui_v2.tabs.dreambooth_derivations import derive as derive_dreambooth
from test_v2_v1_parity import TABS

SD_SCRIPTS = Path(__file__).resolve().parents[1] / "sd-scripts"
if str(SD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SD_SCRIPTS))

SCRIPTS = {
    "lora": lora_tab.ARCHITECTURE_SCRIPTS,
    "dreambooth": dreambooth_tab.ARCHITECTURE_SCRIPTS,
    "finetune": finetune_tab.ARCHITECTURE_SCRIPTS,
    "textual_inversion": textual_inversion_tab.ARCHITECTURE_SCRIPTS,
    "anima_lllite": anima_lllite_tab.ARCHITECTURE_SCRIPTS,
}


@pytest.mark.parametrize(
    "text,sizes",
    [
        ("", []),
        (None, []),
        ("768", [(768, 768)]),
        ("768, 512", [(768, 768), (512, 512)]),
        ("768;512 256", [(768, 768), (512, 512), (256, 256)]),
        ("768x1024, 1024X768", [(768, 1024), (1024, 768)]),
        ("768,", [(768, 768)]),
    ],
)
def test_extra_resolutions_parse(text, sizes):
    assert parse_extra_resolutions(text) == sizes


@pytest.mark.parametrize(
    "text,named",
    [
        ("abc", "abc"),
        ("768x", "768x"),
        ("0", "0"),
        ("768x0", "768x0"),
        ("-512", "-512"),
    ],
)
def test_a_bad_entry_is_named(text, named):
    with pytest.raises(MultiResolutionError, match=f"'{named}'"):
        parse_extra_resolutions(f"1024, {text}")


@pytest.mark.parametrize(
    "resolution,extras,sizes",
    [
        ("1024", "", []),
        ("1024,1024", "768, 512", [(512, 512), (768, 768), (1024, 1024)]),
        ("1024", "768, 768, 1024", [(768, 768), (1024, 1024)]),
        ("1024", "1024x768 768x1024", [(768, 1024), (1024, 768), (1024, 1024)]),
        ("768,1024", "512", [(512, 512), (768, 1024)]),
    ],
)
def test_training_sizes(resolution, extras, sizes):
    values = {"resolution": resolution, "extra_resolutions": extras}
    assert training_sizes(values) == sizes


@pytest.mark.parametrize("resolution", ["", "big", "1,2,3"])
def test_training_sizes_name_a_bad_resolution(resolution):
    with pytest.raises(MultiResolutionError, match="Resolution"):
        training_sizes({"resolution": resolution, "extra_resolutions": "512"})


def make_dataset(root: Path, with_reg: bool = True) -> dict:
    """An image folder with the folder names sd-scripts reads and ignores."""
    train = root / "ünï images"
    for name in ("10_cat", "2_dog_big", "notes", "0_zero", "-1_neg", "x_1"):
        (train / name).mkdir(parents=True)
    (train / "5_file.txt").write_text("not a folder", encoding="utf-8")
    run = {"train_data_dir": str(train)}
    if with_reg:
        (root / "reg" / "1_cat").mkdir(parents=True)
        run["reg_data_dir"] = str(root / "reg")
    return run


def normal(subsets):
    return sorted(
        ({**s, "image_dir": Path(s["image_dir"])} for s in subsets),
        key=lambda s: (s["is_reg"], s["image_dir"].name),
    )


def test_subsets_equal_what_sd_scripts_builds(tmp_path):
    from library.config_util import generate_dreambooth_subsets_config_by_subdirs

    run = make_dataset(tmp_path)
    ours = dataset_config(run, [(512, 512)], "lora")["datasets"][0]["subsets"]
    theirs = generate_dreambooth_subsets_config_by_subdirs(
        run["train_data_dir"], run["reg_data_dir"]
    )
    assert len(ours) == 3 and normal(ours) == normal(theirs)
    assert [Path(s["image_dir"]).name for s in ours] == ["10_cat", "2_dog_big", "1_cat"]


@pytest.mark.parametrize(
    "sizes,form_skip,skips",
    [
        ([(512, 512)], "", [None]),
        ([(512, 512), (768, 768), (1024, 1024)], "", [None, [512, 512], [768, 768]]),
        # The form's own skip applies where it skips more than the block's.
        ([(512, 512), (768, 768), (1024, 1024)], "600", [None, None, [768, 768]]),
        ([(512, 512), (768, 768), (1024, 1024)], "2000", [None, None, None]),
        ([(512, 512), (768, 768)], "512,512", [None, [512, 512]]),
        # Equal areas take the skip of the last strictly smaller size.
        (
            [(512, 512), (768, 1024), (1024, 768), (1280, 1280)],
            "",
            [None, [512, 512], [512, 512], [1024, 768]],
        ),
    ],
)
def test_each_block_skips_the_next_smaller_size(sizes, form_skip, skips):
    run = {"train_data_dir": "x", "in_json": "meta.json"}
    if form_skip:
        run["skip_image_resolution"] = form_skip
    blocks = dataset_config(run, sizes, "finetune")["datasets"]
    assert [b["resolution"] for b in blocks] == [list(s) for s in sizes]
    assert [b.get("skip_image_resolution") for b in blocks] == skips
    assert all(
        set(b) <= {"resolution", "skip_image_resolution", "subsets"} for b in blocks
    )


def simple_dataset(root: Path) -> Path:
    for name in ("10_cat", "2_dog"):
        (root / name).mkdir(parents=True)
    return root


def prepare(tab, arch, tmp_path, **form):
    """`prepare_run` for `tab` as its Print button calls it, over a dataset in
    `tmp_path` (what `form` sets wins)."""
    registry, derive, training_type, _ = TABS[tab]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    values = {spec.name: spec.default for spec in registry}
    values.update(
        pretrained_model_name_or_path="model.safetensors",
        output_dir=str(out),
        train_data_dir=str(simple_dataset(tmp_path / "ünï images")),
        resolution="1024",
        extra_resolutions="768, 512x640",
        train_batch_size=3,
    )
    values.update(form)
    values["architecture"] = arch
    values.update(derive(values, arch))
    return prepare_run(
        registry,
        values,
        arch_key=arch,
        training_type=training_type,
        arch_scripts=SCRIPTS[tab],
        required_cli_fields=None,
        headless=True,
    )


# tab, architecture, script, ConfigSanitizer(dreambooth, finetuning, controlnet,
# dropout) as the script builds it, and the form values the tab needs.
CASES = {
    "lora": ("lora", "sd15", "train_network", (True, True, False, True), {}),
    "dreambooth": ("dreambooth", "sd15", "train_db", (True, False, False, True), {}),
    "dreambooth-json": (
        "dreambooth",
        "sdxl",
        "sdxl_train",
        (True, True, False, True),
        {"in_json": "meta.json"},
    ),
    "textual_inversion": (
        "textual_inversion",
        "sd_v1v2",
        "train_textual_inversion",
        (True, True, False, False),
        {},
    ),
    "finetune": (
        "finetune",
        "base",
        "fine_tune",
        (False, True, False, True),
        {"in_json": "meta.json"},
    ),
    "anima_lllite": (
        "anima_lllite",
        "anima_lllite",
        "anima_train_control_net_lllite",
        (False, False, True, True),
        {"conditioning_data_dir": "conditioning"},
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_the_dataset_file_is_accepted_by_the_trainers_sd_scripts(
    case, tmp_path, monkeypatch
):
    from library.accelerator_setup import prepare_dataset_args
    from library.args import read_config_from_file
    from library.config_util import (
        BlueprintGenerator,
        ConfigSanitizer,
        load_user_config,
    )

    tab, arch, script, sanitizer, form = CASES[case]
    (tmp_path / "conditioning").mkdir()
    form = {
        key: str(tmp_path / value) if key == "conditioning_data_dir" else value
        for key, value in form.items()
    }
    prepared = prepare(tab, arch, tmp_path, **form)
    assert prepared.sizes == ((512, 640), (768, 768), (1024, 1024))
    toml_path = prepared.write().toml_path

    parser = importlib.import_module(script).setup_parser()
    # sd-scripts parses sys.argv a second time, once the TOML has set defaults.
    monkeypatch.setattr(sys, "argv", [script, "--config_file", toml_path])
    args = read_config_from_file(parser.parse_args(), parser)
    prepare_dataset_args(args, script != "train_db")
    blueprint = BlueprintGenerator(ConfigSanitizer(*sanitizer)).generate(
        load_user_config(args.dataset_config), args
    )

    datasets = blueprint.dataset_group.datasets
    assert [d.params.resolution for d in datasets] == [
        (512, 640),
        (768, 768),
        (1024, 1024),
    ]
    assert [d.params.skip_image_resolution for d in datasets] == [
        None,
        (512, 640),
        (768, 768),
    ]
    assert {d.params.batch_size for d in datasets} == {3}  # from the run TOML
    subsets = [Path(sub.params.image_dir).name for sub in datasets[0].subsets]
    assert subsets == {
        "dreambooth-json": ["ünï images"],
        "finetune": ["ünï images"],
        "anima_lllite": ["ünï images"],
    }.get(case, ["10_cat", "2_dog"])
    if case in ("dreambooth-json", "finetune"):
        assert datasets[0].subsets[0].params.metadata_file == "meta.json"


def test_a_path_with_non_ascii_spaces_and_backslash_sequences_survives(tmp_path):
    path = "C:\\xampp\\ünï code\\new table\\ 10_cat"
    datasets = {
        "datasets": [{"resolution": [64, 64], "subsets": [{"image_dir": path}]}]
    }
    run_path = write_run_toml({"output_name": path}, str(tmp_path), "lora", datasets)
    written = toml.load(run_path)
    assert written["output_name"] == path
    assert toml.load(written["dataset_config"])["datasets"][0]["subsets"][0] == {
        "image_dir": path
    }


@pytest.mark.parametrize(
    "form,message",
    [
        ({"extra_resolutions": "768, big"}, "'big'"),
        ({"dataset_config": "mine.toml"}, "Dataset config file exclude each other"),
        ({"dataset_class": "my.Dataset"}, "Dataset class exclude each other"),
        ({"additional_parameters": "--train_data_dir /b"}, "ignores --train_data_dir"),
        ({"additional_parameters": "--resolution=512"}, "ignores --resolution"),
    ],
)
def test_a_form_that_cannot_make_a_dataset_file_is_refused(form, message, tmp_path):
    with pytest.raises(RunNotReady, match=message):
        prepare("dreambooth", "sd15", tmp_path, **form)


def test_an_image_folder_without_numbered_folders_is_refused(tmp_path):
    (tmp_path / "plain").mkdir()
    with pytest.raises(RunNotReady, match="no image folder"):
        prepare("finetune", "sdxl", tmp_path, train_data_dir=str(tmp_path / "plain"))


def test_blank_extras_leave_the_run_as_it_was(tmp_path):
    prepared = prepare("lora", "sd15", tmp_path, extra_resolutions=" ")
    assert prepared.sizes == ()
    written = toml.load(prepared.write().toml_path)
    assert "dataset_config" not in written
    assert not list((tmp_path / "out").glob("*_dataset.toml"))


def test_a_written_run_points_at_its_dataset_file_read_when_it_starts(tmp_path):
    prepared = prepare("lora", "sd15", tmp_path)
    (Path(prepared.run_config["train_data_dir"]) / "5_late").mkdir()  # queued run
    toml_path = Path(prepared.write().toml_path)
    dataset_path = Path(toml.load(toml_path)["dataset_config"])
    assert dataset_path == toml_path.with_name(f"{toml_path.stem}_dataset.toml")
    names = [
        Path(s["image_dir"]).name
        for s in toml.load(dataset_path)["datasets"][0]["subsets"]
    ]
    assert names == ["10_cat", "2_dog", "5_late"]
    assert "train_data_dir" in toml.load(toml_path)


@pytest.mark.parametrize(
    "extras,steps", [("", 100), ("512", 200), ("512, 768x640", 300), ("big", 100)]
)
def test_stop_text_encoder_steps_count_each_size(extras, steps, tmp_path):
    folder = tmp_path / "10_cat"
    folder.mkdir(parents=True)
    for i in range(5):
        (folder / f"{i}.png").write_bytes(b"")
    values = {
        "train_data_dir": str(tmp_path),
        "stop_text_encoder_training": 50,
        "epoch": 2,
        "resolution": "1024",
        "extra_resolutions": extras,
    }
    assert derive_dreambooth(values, "sd15")["max_train_steps"] == steps


@pytest.mark.parametrize("form_skip,steps", [("", 4), ("400", 3)])
def test_stop_text_encoder_steps_leave_out_the_images_a_size_skips(
    form_skip, steps, tmp_path
):
    """A 600 px image trains at 256, 512 and 1024, a 100 px one at 256 only; the
    form's own skip drops the small one everywhere."""
    folder = tmp_path / "1_cat"
    folder.mkdir(parents=True)
    Image.new("RGB", (600, 600)).save(folder / "big.png")
    Image.new("RGB", (100, 100)).save(folder / "small.png")
    values = {
        "train_data_dir": str(tmp_path),
        "stop_text_encoder_training": 50,
        "epoch": 1,
        "resolution": "1024",
        "extra_resolutions": "512, 256",
        "skip_image_resolution": form_skip,
    }
    assert derive_dreambooth(values, "sd15")["max_train_steps"] == steps


def test_extra_resolutions_round_trip_through_save_and_open(tmp_path):
    for tab in CASES.values():
        registry = TABS[tab[0]][0]
        values = {spec.name: spec.default for spec in registry}
        values["extra_resolutions"] = "768, 512x640"
        path = str(tmp_path / f"{tab[0]}.toml")
        save_config(registry, values, path)
        assert load_config(registry, path)["extra_resolutions"] == "768, 512x640"


def test_leco_has_no_extra_resolutions():
    assert "extra_resolutions" not in TABS["leco"][0].names()
