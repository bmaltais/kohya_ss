"""#2965: with Max train steps 0 and Max train epoch 0, the GUI sends Epoch as
``max_train_epochs`` and lets sd-scripts count the steps (it knows the buckets).

Each case builds the real command through the tab's print-command entry (the
layer-1 path of ``test_preset_commands``) on a scratch dataset of 63 images and
reads the TOML the GUI wrote.
"""

import pytest

import test_preset_commands as layer1

TABS_WITH_EPOCH_RULE = ["lora", "dreambooth", "textual_inversion", "finetune"]
IMAGES = 63


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("max-train-epochs")
    (root / "data" / "1_img").mkdir(parents=True)
    for i in range(IMAGES):
        (root / "data" / "1_img" / f"{i}.jpg").write_bytes(b"")
    (root / "out").mkdir()
    (root / "model.safetensors").write_bytes(b"")
    (root / "empty.toml").write_text("")
    return root


def toml_for(tab, root, **overrides):
    case = layer1.Case(tab, "epochs", overrides=tuple(overrides.items()))
    _, config = layer1.build_command(case, root)
    return config


def epoch_fields(**overrides):
    return {
        "epoch": 25,
        "train_batch_size": 4,
        "max_train_steps": 0,
        "max_train_epochs": 0,
        "stop_text_encoder_training": 0,
        **overrides,
    }


@pytest.mark.parametrize("tab", TABS_WITH_EPOCH_RULE)
def test_epoch_is_sent_when_steps_and_epochs_are_zero(tab, dataset):
    config = toml_for(tab, dataset, **epoch_fields())
    assert config["max_train_epochs"] == 25
    assert "max_train_steps" not in config


@pytest.mark.parametrize("tab", TABS_WITH_EPOCH_RULE)
def test_user_set_steps_pass_through(tab, dataset):
    config = toml_for(tab, dataset, **epoch_fields(max_train_steps=100))
    assert config["max_train_steps"] == 100
    assert "max_train_epochs" not in config


@pytest.mark.parametrize("tab", TABS_WITH_EPOCH_RULE)
def test_user_set_max_train_epochs_pass_through(tab, dataset):
    config = toml_for(tab, dataset, **epoch_fields(max_train_epochs=5))
    assert config["max_train_epochs"] == 5
    assert "max_train_steps" not in config


def test_lora_warmup_percent_stays_a_fraction(dataset):
    config = toml_for("lora", dataset, **epoch_fields(lr_warmup=10))
    assert config["lr_warmup_steps"] == pytest.approx(0.1)
    assert config["max_train_epochs"] == 25


def test_dreambooth_stop_te_percent_becomes_steps(dataset):
    # train_db.py takes stop_text_encoder_training as an absolute step, so the
    # GUI keeps a step count for the percentage: ceil(63 / 4 * 25) = 394 steps.
    config = toml_for(
        "dreambooth", dataset, **epoch_fields(stop_text_encoder_training=50)
    )
    assert config["max_train_steps"] == 394
    assert config["stop_text_encoder_training"] == 197
    assert "max_train_epochs" not in config


def test_dreambooth_stop_te_minus_one_is_not_scaled(dataset):
    config = toml_for(
        "dreambooth", dataset, **epoch_fields(stop_text_encoder_training=-1)
    )
    assert config["stop_text_encoder_training"] == -1
    assert config["max_train_epochs"] == 25
