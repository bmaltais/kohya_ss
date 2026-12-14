"""The Extra resolutions box: train the same images at more sizes (#2723).

It is `gui_only`: it round-trips through Save and Open but never goes into the
run TOML. `run_preparation` turns it into a dataset config file (see
`multi_resolution.py`). The tabs with an image dataset get it, beside the
bucket fields.
"""

from .fields import FieldSpec, Widget

HELP = (
    "The same images are also trained at these sizes, besides Resolution. "
    "Separate sizes with commas and write WIDTHxHEIGHT for a size that is not "
    "square (768x1024). Leave empty to train at one size."
)


def extra_resolutions_fields(training_type: str) -> list:
    return [
        FieldSpec(
            name="extra_resolutions",
            widget=Widget.TEXTBOX,
            default="",
            label="Extra resolutions",
            info=HELP,
            gui_only=True,
            group="basic",
            training_types=frozenset({training_type}),
        )
    ]
