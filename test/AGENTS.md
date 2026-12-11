# test/

## Purpose

Fixture data for the pytest suite and manual end-to-end runs, plus one standalone unittest for launcher behavior. Layer 3 of #3621 will replace the manual end-to-end part of this folder. Distinct from `tests/` (plural) at the repo root, which is the automated pytest suite — see `tests/AGENTS.md`.

## Ownership

Mixed. `test_allowed_paths.py` is a real regression test. `config/` holds fixtures that `tests/` loads (for example `test/config/locon-AdamW8bit-toml.json`), so do not rename or delete a file there without checking `grep -rn test/config tests`. The rest (`ft/`, `log/`, `logs/`, `masked_loss/`, `output/`, `img*/`) is scratch data from manual runs.

## Local Contracts

- `test_allowed_paths.py` loads the root `kohya_gui.py` launcher by file path (via `importlib.util.spec_from_file_location`), not `import kohya_gui`, because the launcher script and the `kohya_gui/` package share a name — follow the same pattern for any new launcher-level test.
- `config/` holds sample training settings JSON and TOML files (dreambooth, LoRA, LoCon, LoHa, LoKr, DyLoRA, TI, SDXL variants). `tests/` loads some of them, and they are also inputs for manual runs. They are separate from the shipped presets in `presets/`.
- `masked_loss/` holds a small fixed sample image set used to manually verify masked-loss training.
- `logs/`, `log/`, `ft/`, `output/` are run artifacts (tensorboard logs, checkpoints, generated configs) from prior manual test runs — timestamped, disposable, safe to prune; not meant to be committed as fixtures going forward.
- `img with spaces/` exists specifically to catch path-quoting bugs in generated CLI commands — keep the space in the folder name.

## Work Guidance

- New launcher/CLI-argument-forwarding tests belong here as standalone unittests, following `test_allowed_paths.py`'s import pattern.
- New pure-logic unit tests for `kohya_gui/` modules belong in `tests/` instead.
- Don't commit new large run artifacts under `logs/`/`output/`/`ft/` — clean up scratch runs rather than checking them in.

## Verification

- Run with `uv run pytest test/test_allowed_paths.py`. CI runs it together with `tests/`.

## Child DOX Index

None.
