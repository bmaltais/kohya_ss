# Contributing

Bug reports, fixes and docs are welcome. Open an issue first for a large change.

## Branches

- `dev` collects the next release. Open every pull request against `dev`.
- `master` is the default branch and only moves when a release is cut, by merging `dev`. Users install from `master`, so do not target it.
- `Fixes #N` in a pull request closes the issue when the change reaches `master`, so a fixed issue stays open until the release.

## Set up

Install [`uv`](https://astral.sh/uv) and [Git](https://git-scm.com/downloads), then clone with the submodule:

```bash
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
git switch dev
```

`uv` downloads Python 3.11 and the dependencies on the first `uv run`. Start the GUI with `./gui-uv.sh` on Linux and macOS, or `gui-uv.bat` on Windows.

## Before you open a pull request

1. Run the tests:

   ```bash
   uv run pytest
   ```

   The suite needs no GPU and no model weights. It needs the `sd-scripts` submodule checked out. CI runs the same tests on every pull request.

2. Format changed Python files with Black:

   ```bash
   uv run black <file>
   ```

3. Keep one fix or one feature per pull request. Small pull requests get reviewed and merged faster.

4. Do not edit files inside `sd-scripts/`. It is a submodule of [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts). If a fix needs a change there, describe it in the pull request.

5. Add a test for new logic in `kohya_gui/` when a unit test can cover it. See `tests/AGENTS.md` for how the suite is laid out.

## Dependencies

`pyproject.toml` and `uv.lock` are the only dependency files. Change a pin in `pyproject.toml`, then run `uv lock`, and commit both files. CI fails if the lock is out of date.

## Reporting a security problem

Do not open a public issue. Follow [SECURITY.md](SECURITY.md).
