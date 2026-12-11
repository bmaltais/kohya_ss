"""Architecture scoping for generated FieldSpecs.

`tabs/*_fields_generated.py` is machine-written and must not be edited, but it
marks some fields as universal (`archs=None`) that sd-scripts only uses for
some architectures (`v2` and `v_parameterization` on the SD1/SD2 trainers). The
hand-written `tabs/*_fields.py` narrow those fields here, so a regeneration
cannot undo the scoping.
"""

from dataclasses import replace
from typing import Iterable

from .fields import FieldSpec


def scope_archs(specs: Iterable[FieldSpec], scopes: dict) -> list:
    """Return `specs` with `archs` replaced for each name in `scopes`.

    Raises if a name is not among `specs`, so a renamed or dropped field fails
    loudly instead of silently losing its scope.
    """
    specs = list(specs)
    unknown = set(scopes) - {s.name for s in specs}
    if unknown:
        raise ValueError(f"arch scope for unknown fields: {sorted(unknown)}")
    return [
        replace(s, archs=frozenset(scopes[s.name])) if s.name in scopes else s
        for s in specs
    ]
