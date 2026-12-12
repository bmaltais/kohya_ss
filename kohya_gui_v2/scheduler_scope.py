"""Which LR scheduler reads which knob.

The generated specs show every scheduler argument all the time. sd-scripts
reads each one for a few schedulers only (`get_scheduler_fix` in
`sd-scripts/library/optimizer.py`), so a knob shows only while the picked
scheduler uses it. A custom `lr_scheduler_type` replaces the named scheduler,
and then none of them applies. Checked against the table below by
tests/test_v2_first_view.py.
"""

from dataclasses import replace
from typing import Iterable

from .fields import VisibleWhen

# knob -> the `lr_scheduler` values that read it.
SCHEDULER_KNOBS = {
    "lr_scheduler_num_cycles": frozenset(
        {"cosine_with_restarts", "cosine_with_min_lr", "warmup_stable_decay"}
    ),
    "lr_scheduler_power": frozenset({"polynomial"}),
    "lr_scheduler_min_lr_ratio": frozenset(
        {"cosine_with_min_lr", "warmup_stable_decay"}
    ),
    "lr_scheduler_timescale": frozenset({"inverse_sqrt"}),
    "lr_decay_steps": frozenset({"warmup_stable_decay"}),
}


def _read_by(schedulers: frozenset) -> VisibleWhen:
    return VisibleWhen(
        deps=frozenset({"lr_scheduler", "lr_scheduler_type"}),
        predicate=lambda values: (
            not values.get("lr_scheduler_type")
            and values.get("lr_scheduler") in schedulers
        ),
    )


def scope_scheduler_knobs(specs: Iterable) -> list:
    """`specs` with each scheduler knob visible only for the schedulers that
    read it. Raises if a knob is not among `specs`, like `scope_archs`."""
    specs = list(specs)
    unknown = set(SCHEDULER_KNOBS) - {s.name for s in specs}
    if unknown:
        raise ValueError(f"scheduler knobs missing from the specs: {sorted(unknown)}")
    return [
        (
            replace(s, visible_when=_read_by(SCHEDULER_KNOBS[s.name]))
            if s.name in SCHEDULER_KNOBS
            else s
        )
        for s in specs
    ]
