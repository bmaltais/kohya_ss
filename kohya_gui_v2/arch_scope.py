"""Architecture scoping for generated FieldSpecs.

`tabs/*_fields_generated.py` is machine-written and must not be edited, but it
marks some fields as universal (`archs=None`) that sd-scripts only uses for
some architectures (`v2` and `v_parameterization` on the SD1/SD2 trainers). The
hand-written `tabs/*_fields.py` narrow those fields here, so a regeneration
cannot undo the scoping. The same goes for dropdown choices that differ per
trainer (`ARCH_CHOICES`, `scope_choices`).
"""

from dataclasses import replace
from typing import Iterable

from .fields import FieldSpec

# The architectures whose trainer loads its VAE from `--ae` (flux_train*.py,
# lumina_train*.py) and never reads `--vae`; every other trainer reads `--vae`.
AE_ARCHS = frozenset({"flux1", "lumina"})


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


def vae_scope(arch_choices: Iterable[str]) -> dict:
    """The `scope_archs` entry that leaves one VAE field per architecture: `vae`
    only on the architectures whose trainer reads `--vae`, so it hides where
    `ae` shows. Both components stay, so a config that holds both keys still
    round-trips through Open and Save; only the trainer's own key reaches its
    run config. For the tabs that have an `ae` field."""
    return {"vae": set(arch_choices) - AE_ARCHS}


def label_vae(specs: Iterable[FieldSpec]) -> list:
    """`specs` with the VAE fields named as the trainers name them: "VAE path"
    for `vae` and "AE path" for `ae` (Flux, Lumina)."""
    changes = {
        "vae": {
            "label": "VAE path",
            "info": "A VAE checkpoint to use instead of the one in the model "
            "(optional for Stable Diffusion models)",
        },
        "ae": {"label": "AE path"},
    }
    return [replace(s, **changes[s.name]) if s.name in changes else s for s in specs]


def hide_fields(specs: Iterable[FieldSpec], names: Iterable[str]) -> list:
    """Return `specs` with the named fields `hidden`: they keep their
    component, so a config that holds them still opens and saves, but the page
    never shows them. Raises if a name is not among `specs`, like `scope_archs`.
    """
    specs = list(specs)
    names = set(names)
    unknown = names - {s.name for s in specs}
    if unknown:
        raise ValueError(f"hidden fields not among the specs: {sorted(unknown)}")
    return [replace(s, hidden=True) if s.name in names else s for s in specs]


# Dropdown choices the generated specs offer as the union over every trainer's
# parser, narrowed here to what each architecture's own parser accepts (`None`:
# an architecture not listed keeps the full list). Checked against the parsers
# by tests/test_v2_sdscripts_drift.py, so a submodule bump that changes a
# parser's choices fails there.
_TIMESTEP_SAMPLING_BASE = [
    "sigma",
    "uniform",
    "sigmoid",
    "shift",
    "flux_shift",
]
ARCH_CHOICES = {
    "timestep_sampling": {
        "flux1": _TIMESTEP_SAMPLING_BASE + ["truncated_logit_normal"],
        "hunyuan_image": _TIMESTEP_SAMPLING_BASE + ["truncated_logit_normal"],
        "anima": _TIMESTEP_SAMPLING_BASE + ["truncated_logit_normal"],
        "lumina": _TIMESTEP_SAMPLING_BASE + ["nextdit_shift"],
        "moss_image": _TIMESTEP_SAMPLING_BASE + ["truncated_logit_normal"],
    },
}


def scope_choices(specs: Iterable[FieldSpec], tables: dict = ARCH_CHOICES) -> list:
    """Return `specs` with `choices_for_arch` set for each name in `tables`
    ({field name: {arch key: choices}}). An architecture the table does not list
    gets the spec's full `choices`.

    Raises if a name is not among `specs`, like `scope_archs`.
    """
    specs = list(specs)
    unknown = set(tables) - {s.name for s in specs}
    if unknown:
        raise ValueError(f"arch choices for unknown fields: {sorted(unknown)}")

    def for_arch(spec, by_arch):
        return lambda arch_key: by_arch.get(arch_key, spec.choices)

    return [
        (
            replace(s, choices_for_arch=for_arch(s, tables[s.name]))
            if s.name in tables
            else s
        )
        for s in specs
    ]
