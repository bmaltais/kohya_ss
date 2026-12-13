"""Dataset balancing renames each concept folder to `<repeats>_<name>`."""

import pytest

from kohya_gui import dataset_balancing_gui


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    monkeypatch.setattr(dataset_balancing_gui, "msgbox", lambda *args: None)


def make_concept(root, name, files):
    folder = root / name
    folder.mkdir()
    for file in files:
        (folder / file).touch()


def folders(root):
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def test_counts_every_image_the_trainer_reads_and_nothing_else(tmp_path):
    make_concept(
        tmp_path, "1_cat", ["a.JPG", "b.jxl", "c.bmp", "d.png", "e.gif", "a.txt"]
    )
    dataset_balancing_gui.dataset_balancing(100, str(tmp_path), False)
    assert folders(tmp_path) == ["25_cat"]


def test_a_number_in_braces_multiplies_the_repeats(tmp_path):
    make_concept(tmp_path, "{2}10_cat", ["a.png", "b.png"])
    dataset_balancing_gui.dataset_balancing(100, str(tmp_path), True)
    assert folders(tmp_path) == ["100_cat"]


def test_a_file_beside_the_concept_folders_is_left_alone(tmp_path):
    make_concept(tmp_path, "1_cat", ["a.png", "b.png"])
    (tmp_path / "10_notes.txt").touch()
    dataset_balancing_gui.dataset_balancing(100, str(tmp_path), False)
    assert folders(tmp_path) == ["50_cat"]
    assert (tmp_path / "10_notes.txt").is_file()
