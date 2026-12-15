"""The Additional parameters box of v1's Advanced section: free arguments for
sd-scripts options the form has no field for.

It is `gui_only`: it round-trips through Save and Open (and v1's .json and
config.toml) but never goes into the run TOML. `tab_builder.do_train` puts its
arguments at the end of the trainer command, after `--config_file`, so they win
over the TOML as in v1. Every tab has it: v1's LeCo and Anima LLLite tabs never
had the box, but rare sd-scripts flags stay in this box instead of getting
widgets, so without it they would be unreachable there.
"""

from .fields import FieldSpec, Widget


def additional_parameters_fields(training_type: str) -> list:
    return [
        FieldSpec(
            name="additional_parameters",
            widget=Widget.TEXTBOX,
            default="",
            label="Additional parameters",
            gui_only=True,
            group="advanced",
            training_types=frozenset({training_type}),
        )
    ]
