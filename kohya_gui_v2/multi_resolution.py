"""Train the same images at several sizes (#2723).

A person lists extra sizes in one GUI-only field (`extra_resolutions`); the run
then reads a dataset config with one `[[datasets]]` block per size, written
beside the run TOML (`run_preparation.PreparedRun.write`). This module only
parses the sizes and builds that dict. It imports neither Gradio nor sd-scripts.

A block holds `resolution` and the subsets, plus `skip_image_resolution` when
it needs one. Every other option (batch size, buckets, captions, repeats
default, ...) is left out on purpose: sd-scripts' `BlueprintGenerator.generate`
falls back to the run TOML's own arguments for what a block does not set.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

Size = tuple[int, int]

_ENTRY = re.compile(r"([0-9]+)(?:[xX]([0-9]+))?")
_SEPARATORS = re.compile(r"[,;\s]+")


class MultiResolutionError(ValueError):
    """The sizes or the folders cannot make a dataset config. The message is for
    the person."""


def area(size: Size) -> int:
    return size[0] * size[1]


def parse_extra_resolutions(text) -> list[Size]:
    """The sizes in `text`: entries split on commas, semicolons or whitespace,
    each `768` (square) or `768x1024`. Whole numbers above zero only."""
    sizes = []
    for entry in _SEPARATORS.split(str(text or "")):
        if not entry:
            continue
        match = _ENTRY.fullmatch(entry)
        if not match:
            raise MultiResolutionError(
                f"Extra resolutions: '{entry}' is not a size. Write 768 for a "
                "square size or 768x1024, and separate sizes with commas."
            )
        width = int(match[1])
        height = int(match[2] or width)
        if width < 1 or height < 1:
            raise MultiResolutionError(
                f"Extra resolutions: '{entry}' must be above zero."
            )
        sizes.append((width, height))
    return sizes


def parse_size(text, label: str) -> Size:
    """A size as sd-scripts' own `--resolution` and `--skip_image_resolution`
    read it: `size` or `width,height`."""
    parts = [part.strip() for part in str(text or "").split(",")]
    if (
        len(parts) not in (1, 2)
        or not all(re.fullmatch("[0-9]+", part) for part in parts)
        or not all(int(part) > 0 for part in parts)
    ):
        raise MultiResolutionError(
            f"{label}: '{text}' is not a size. Write 1024 or 1024,1024."
        )
    return int(parts[0]), int(parts[-1])


def training_sizes(values: dict) -> list[Size]:
    """Resolution plus the extra sizes, each once, smallest area first. Empty
    when the extras are blank: then the run is the same as without the field."""
    extras = parse_extra_resolutions(values.get("extra_resolutions"))
    if not extras:
        return []
    sizes = {parse_size(values.get("resolution"), "Resolution"), *extras}
    return sorted(sizes, key=lambda size: (area(size), size))


def _next_smaller(size: Size, sizes: Sequence[Size]) -> Size | None:
    """The largest of `sizes` (smallest area first) with a smaller area."""
    smaller = [other for other in sizes if area(other) < area(size)]
    return smaller[-1] if smaller else None


def _form_skip_area(values: dict) -> int:
    """The area of the form's own `skip_image_resolution`, 0 when blank."""
    skip = values.get("skip_image_resolution")
    return area(parse_size(skip, "Skip image resolution")) if skip else 0


def skip_areas(values: dict) -> list[int]:
    """For each training size, the area up to which it skips images. Empty when
    the extras are blank."""
    sizes = training_sizes(values)
    if not sizes:
        return []
    form_area = _form_skip_area(values)
    return [max(form_area, area(_next_smaller(s, sizes) or (0, 0))) for s in sizes]


def _dreambooth_subsets(train_data_dir, reg_data_dir) -> list[dict]:
    """What sd-scripts' `generate_dreambooth_subsets_config_by_subdirs` builds
    (a test compares the two), with the subfolders sorted so the file is stable."""
    subsets = []
    for base_dir, is_reg in ((train_data_dir, False), (reg_data_dir, True)):
        if not base_dir or not Path(base_dir).is_dir():
            continue
        for subdir in sorted(Path(base_dir).iterdir(), key=lambda path: path.name):
            if not subdir.is_dir():
                continue
            repeats, *tokens = subdir.name.split("_")
            try:
                num_repeats = int(repeats)
            except ValueError:
                continue
            if num_repeats < 1:
                continue
            subsets.append(
                {
                    "image_dir": str(subdir),
                    "num_repeats": num_repeats,
                    "is_reg": is_reg,
                    "class_tokens": "_".join(tokens),
                }
            )
    return subsets


def _subsets(run_config: dict, training_type: str) -> list[dict]:
    """The subsets the trainer builds by itself from the run TOML's folders."""
    train_data_dir = run_config.get("train_data_dir")
    if training_type == "anima_lllite":
        if not train_data_dir or not Path(train_data_dir).is_dir():
            return []
        subset = {"image_dir": train_data_dir, "num_repeats": 1}
        if run_config.get("conditioning_data_dir"):
            subset["conditioning_data_dir"] = run_config["conditioning_data_dir"]
        return [subset]
    # The run TOML carries `in_json` only for the scripts that read it.
    if run_config.get("in_json"):
        return [{"image_dir": train_data_dir, "metadata_file": run_config["in_json"]}]
    return _dreambooth_subsets(train_data_dir, run_config.get("reg_data_dir"))


def dataset_config(run_config: dict, sizes: Sequence[Size], training_type: str) -> dict:
    """The dataset config for `sizes` (smallest area first, as `training_sizes`
    gives them): one block per size over the same subsets.

    Each block after the smallest skips the images that are no bigger than the
    next smaller size, so a small image is not blown up for a big block
    (`skip_image_resolution`, sd-scripts docs/config_README-en.md). The form's own
    `skip_image_resolution` is left to apply when it skips more than that."""
    subsets = _subsets(run_config, training_type)
    if not subsets:
        raise MultiResolutionError(
            "Extra resolutions: no image folder found. Use the folder that holds "
            "the <repeats>_<name> folders (e.g. 10_my_concept)."
        )
    form_area = _form_skip_area(run_config)
    datasets = []
    for size in sizes:
        block: dict = {"resolution": list(size)}
        smaller = _next_smaller(size, sizes)
        if smaller and area(smaller) >= form_area:
            block["skip_image_resolution"] = list(smaller)
        block["subsets"] = [dict(subset) for subset in subsets]
        datasets.append(block)
    return {"datasets": datasets}
