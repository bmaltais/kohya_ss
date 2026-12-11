---
name: sync-sd-scripts
description: Use when moving the sd-scripts submodule to a newer upstream release, bumping the dependency pins that sd-scripts requires, or checking whether an sd-scripts update breaks the GUI.
---

# Sync sd-scripts

The GUI pins one sd-scripts commit and a set of library versions that match it. A sync moves both and proves nothing broke. Work on a branch off `dev`.

1. Pick a tag, not `main`. `git -C sd-scripts fetch --tags && git -C sd-scripts tag --sort=-v:refname | head -5`. The branch tip may hold unreleased work. Read the upstream release notes between the pinned tag (`git -C sd-scripts describe --tags`) and the new one for removed flags and dependency changes.
2. Compare the parsers. List the scripts the GUI launches: `grep -rhoE "sd-scripts/[A-Za-z0-9_/]+\.py" kohya_gui | sort -u`. For each script, build its parser at the old and at the new tag and diff every action: option strings, `dest`, type, `nargs`, `choices`, default, `required`. Build the parsers from `git archive` copies of both tags, with the heavy imports stubbed or from a real environment. Ignore positional arguments, which diff tools report as removed and added. Sort the result:
   - removed, renamed or retyped flags that the GUI sends are blockers. Fix the GUI.
   - added flags are optional features. Leave them for later PRs.
3. Move the submodule: `git -C sd-scripts checkout <tag>`, then `git add sd-scripts`. This commit changes nothing else, so it can be reverted alone. Check that every script still imports on the old library pins. Upstream often says the previous libraries still work.
4. Align the dependencies in a second commit. Diff upstream `requirements.txt` between the tags: `git -C sd-scripts diff <old>..<new> -- requirements.txt`. Set the matching pins in the `dependencies` list of `pyproject.toml`, and raise the torch floor in the dependency groups when upstream did. Run `uv lock`. The lock diff may change only the packages you meant to move, plus their dependencies. `library = { path = "sd-scripts" }` installs sd-scripts from the submodule, so it has no pin. `tests/test_security_dependency_pins.py` and `tests/test_gradio_pin_policy.py` guard floors the pins must not drop below.
5. Check for API breaks in the GUI. List the direct uses of the libraries that moved: `grep -rnE "^\s*(from|import) (transformers|diffusers|huggingface_hub|accelerate|safetensors)" kohya_gui kohya_gui.py tools`. Import each of those modules in the new environment, and import the sd-scripts symbols that `tools/*.py` use. Run the captioning and conversion tabs against a small input, because they call library APIs at run time. When an sd-scripts script cannot import on the new libraries and upstream has no fix, hide that tab and say so in the release notes. The BLIP v1 tab was hidden for this reason.
6. Run the preset check: `uv run pytest -q tests/test_preset_commands.py`. A failure names the tab, the preset and the key. Fix the GUI side. An entry in `KNOWN_MISMATCHES` needs a real, understood mismatch and a written reason.
7. Run the full suite, then the GPU smoke test once, at the end. The smoke test needs a GPU and model downloads. An agent without a GPU asks the owner to run it. Use the instructions in `tests/AGENTS.md` (Smoke runner section); CI already runs the CPU smoke case on Linux and Windows.
8. Add the user-visible changes to the "Upcoming release (dev)" entry in `README.md`: removed tabs, changed defaults, and the need to run `uv sync` after the update.

## Done when

- The submodule sits on a tag, and `git -C sd-scripts describe --tags` prints it.
- Every flag the GUI sends is accepted by the new parsers: `uv run pytest -q tests/test_preset_commands.py` passes.
- `uv lock --check` passes, and `uv run pytest -q tests/ test/test_allowed_paths.py` passes.
- The PR description lists the blocker, added and removed flags, the lock diff and the GPU smoke result, or says the smoke test is still owed.
