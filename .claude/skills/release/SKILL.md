---
name: release
description: Use when preparing a kohya_ss release, that is merging dev into master, writing release notes, closing fixed-in-dev issues, or checking the Docker build before a v* tag. The owner decides the version and pushes the tag.
---

# Prepare a release

`dev` collects the next release and `master` moves only here. An agent prepares every step. The owner approves the version, merges to `master` and pushes the tag, because the tag publishes a Docker image to ghcr.io.

1. Check that `dev` is ready. The `Tests` workflow must be green on the `dev` tip: `gh run list --workflow tests.yml --branch dev --limit 1`. The GPU smoke test must have passed since the last change to a training command or the sd-scripts pin. Stop and report when either is missing.
2. Ask the owner for the version number `X.Y.Z`. Set it in `pyproject.toml` (`version`) and in `.release` (written as `vX.Y.Z`), then run `uv lock`, because `uv.lock` records the project version. Commit these three files to `dev` through a PR.
3. Write the release notes from the "Upcoming release (dev)" entry of `README.md`. Rename that heading to `### vX.Y.Z`. Shorten the previous release entry to a link to GitHub Releases, and add a fresh empty "Upcoming release (dev)" entry above it. Keep breaking changes first. Save the notes for the release body in a scratch file, and do not commit it.
4. Open the release PR from `dev` into `master`: `gh pr create --base master --head dev`. Merge it with a merge commit, never a squash, so `master` keeps the history of `dev`.
   The repository deletes a PR's head branch after merge, and here the head is `dev`. Right after the merge, check `git ls-remote --heads origin dev`. If it is gone, recreate it at the tip you merged: `git push origin <dev-tip-sha>:refs/heads/dev`. Deleting `dev` closes every open PR that targets it, so list them before merging (`gh pr list --base dev`) and reopen any that were closed. A ruleset that blocks deleting `dev` (Settings > Rules) prevents this.
5. Check the Docker image before tagging. `docker build --target final --build-arg VERSION=vX.Y.Z -t kohya-ss-gui:test .` builds the same image as `.github/workflows/docker_publish.yml`. It is large (about 10 GB) and slow. `workflow_dispatch` on a branch skips the publish job, so the tag run is the only CI proof. Report whether the local build passed or was skipped for lack of Docker or disk.
6. The owner tags the merged `master` commit with `vX.Y.Z`. The `v*` tag starts `docker_publish`. `gh release create vX.Y.Z --target master --title vX.Y.Z --notes-file <notes file>` creates the tag and the release together.
7. After the tag, watch the build with a single `gh run list --workflow docker_publish.yml --limit 1`. Do not start several watchers.
8. Close the fixed issues: `gh issue list --label fixed-in-dev --state open --json number --jq '.[].number'`, then for each `gh issue close <n> --comment "Fixed in vX.Y.Z."`, with a short pause between calls.
9. Update local `master` and `dev` with `git pull --ff-only`.

## Done when

- `git merge-base --is-ancestor origin/dev origin/master` succeeds.
- `pyproject.toml`, `.release`, `uv.lock` and the README entry all show `X.Y.Z`.
- The tag `vX.Y.Z` exists on `master`, the GitHub release carries the notes, and the latest `docker_publish` run succeeded.
- `gh issue list --label fixed-in-dev --state open` prints nothing.
- Anything an agent could not do (Docker build, tag, smoke test) is listed for the owner.
