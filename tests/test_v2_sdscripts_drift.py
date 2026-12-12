"""Drift guard: v2's field specs against the pinned sd-scripts parsers.

For every v2 tab and every sd-scripts entry script it drives, the real
`setup_parser()` of the pinned submodule is the truth:

* every `dest` the parser declares is a v2 FieldSpec on that tab (supporting an
  architecture that runs the script), or an `exclude`/`defer` row with a reason
  in the tab's `kohya_gui_v2/reference/gap-analysis-<tab>.md`, or narrowed away
  on purpose in the tab's `_ARCH_SCOPES` (`v2` on SDXL, say). The gap analysis
  is the one exclusion table: it is also what the generators read, so a new arg
  that nobody classified fails here instead of silently never reaching the GUI;
* the reference lists no arg the parser no longer declares;
* every value a dropdown offers for an architecture is one that architecture's
  parser accepts (`choices`), so no pick can be one the trainer rejects (the
  `timestep_sampling` choices differ per trainer);
* every trainer-facing FieldSpec the tab emits for an architecture is a `dest`
  of that architecture's parser (no dead keys: sd-scripts ignores unknown TOML
  keys without a warning).

After bumping the submodule, `uv run python scripts/sync_gap_reference.py` adds
the missing rows, then re-run the generators in `scripts/gen_*_fields.py`.
"""

import importlib
import os
import sys

import pytest

# sd-scripts entry modules import torch at load time; a missing torch must
# fail the suite, not skip it.
import torch  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "sd-scripts")]

import sync_gap_reference  # noqa: E402

REGISTRIES = {
    "lora": "LORA_REGISTRY",
    "dreambooth": "DREAMBOOTH_REGISTRY",
    "finetune": "FINETUNE_REGISTRY",
    "textual_inversion": "TEXTUAL_INVERSION_REGISTRY",
    "leco": "LECO_REGISTRY",
    "anima_lllite": "ANIMA_LLLITE_REGISTRY",
}


def _tab_scripts(tab):
    """{arch key: script module} as the tab's generator maps them."""
    gen = importlib.import_module(f"gen_{tab}_fields")
    return getattr(gen, "ARCH_SCRIPTS", None) or {tab: gen.MODULE_NAME}


def _registry(tab):
    module = importlib.import_module(f"kohya_gui_v2.tabs.{tab}_fields")
    return getattr(module, REGISTRIES[tab])


CASES = [
    (tab, script)
    for tab in REGISTRIES
    for script in sorted(set(_tab_scripts(tab).values()))
]
ARCH_CASES = [
    (tab, arch, script)
    for tab in REGISTRIES
    for arch, script in _tab_scripts(tab).items()
]


@pytest.fixture(scope="module")
def parser_dests():
    cache = {}

    def get(script):
        if script not in cache:
            cache[script] = sync_gap_reference.parser_dests(script)
        return cache[script]

    return get


@pytest.fixture(scope="module")
def reference():
    cache = {}

    def get(tab):
        if tab not in cache:
            cache[tab] = sync_gap_reference.reference_rows(tab)
        return cache[tab]

    return get


@pytest.mark.parametrize("tab,script", CASES)
def test_reference_matches_parser(tab, script, reference, parser_dests):
    rows = reference(tab)[script]
    listed = {name for name, *_ in rows}
    dests = parser_dests(script)
    unclassified = sorted(dests - listed)
    stale = sorted(
        name
        for name, category, *_ in rows
        if name not in dests and not any(k in category for k in ("defect", "dead"))
    )
    assert not unclassified, (
        f"{tab}/{script}: sd-scripts declares args the reference does not "
        f"classify: {unclassified}. Run scripts/sync_gap_reference.py, then "
        "the tab's scripts/gen_*_fields.py."
    )
    assert not stale, (
        f"{tab}/{script}: the reference lists args the parser no longer "
        f"declares: {stale}"
    )


@pytest.mark.parametrize("tab,script", CASES)
def test_every_parser_arg_is_a_field_or_an_excluded_arg_with_a_reason(
    tab, script, reference, parser_dests
):
    registry = _registry(tab)
    scoped = set(
        getattr(
            importlib.import_module(f"kohya_gui_v2.tabs.{tab}_fields"),
            "_ARCH_SCOPES",
            {},
        )
    )
    archs = [a for a, s in _tab_scripts(tab).items() if s == script]
    excluded = {
        name: note
        for name, _category, disposition, note in reference(tab)[script]
        if disposition.startswith(("exclude", "defer"))
    }
    unreasoned = sorted(name for name, note in excluded.items() if not note)
    assert (
        not unreasoned
    ), f"{tab}/{script}: excluded or deferred without a reason: {unreasoned}"

    missing = []
    for dest in sorted(parser_dests(script)):
        if dest in excluded or dest in scoped:
            continue
        spec = next((s for s in registry if s.name == dest and not s.gui_only), None)
        if spec is None or not any(spec.supports_arch(a) for a in archs):
            missing.append(dest)
    assert not missing, (
        f"{tab}/{script}: parser args that are neither a FieldSpec for "
        f"{archs} nor an `exclude`/`defer` row in gap-analysis-{tab}.md: {missing}"
    )


@pytest.mark.parametrize("tab,arch,script", ARCH_CASES)
def test_every_fieldspec_is_accepted_by_the_parser(tab, arch, script, parser_dests):
    dests = parser_dests(script)
    dead = [
        spec.name
        for spec in _registry(tab)
        if not spec.gui_only and spec.supports_arch(arch) and spec.name not in dests
    ]
    assert not dead, (
        f"{tab}/{arch} ({script}): FieldSpecs for this architecture that its "
        f"parser does not declare: {dead}"
    )


# `dynamo_backend` is accelerate's own value list (`tensorrt`); sd-scripts'
# parser misspells it `tensort`, and the key reaches the trainer only through
# accelerate's launch flags, so the parser's list is not the one to match.
_ACCELERATE_OWNED_CHOICES = {"dynamo_backend"}


@pytest.mark.parametrize("tab,arch,script", ARCH_CASES)
def test_dropdown_choices_are_accepted_by_the_architectures_parser(tab, arch, script):
    parser = sync_gap_reference.parser_for(script)
    actions = {a.dest: a for a in parser._actions}
    rejected = {}
    for spec in _registry(tab):
        action = actions.get(spec.name)
        if (
            spec.gui_only
            or not spec.choices
            or not spec.supports_arch(arch)
            or action is None
            or action.choices is None
            or spec.name in _ACCELERATE_OWNED_CHOICES
        ):
            continue
        # What the trainer reads: "" is unset, and v1's run coercers drop
        # placeholders such as max_token_length 75.
        offered = {
            spec.coerce_to_run_toml(c) for c in spec.choices_for(arch) if c != ""
        } - {None, ""}
        bad = sorted(map(str, offered - set(action.choices)))
        if bad:
            rejected[spec.name] = bad
    assert not rejected, (
        f"{tab}/{arch} ({script}): dropdown choices offered for this "
        f"architecture that its parser rejects: {rejected}"
    )
