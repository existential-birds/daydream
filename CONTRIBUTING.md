# Contributing to Daydream

This guide owns the Daydream contribution workflow; [AGENTS.md](AGENTS.md) owns
architecture and runtime contracts. Start with the
[shared agent skill workflow](#shared-agent-skill-workflow) and satisfy
[pull request requirements](#pull-request-requirements) before requesting review.

## Setup

From the repo root (requires Python >= 3.14, [`uv`](https://docs.astral.sh/uv/), Node `24.18.1`
matching `tests/pi_extension/package.json`, e.g. via `mise install node@24.18.1`, and `rg` on `PATH`
for the Pi extension `grep` proof; the gate needs no backend CLIs or model credentials):

```bash
make install
make hooks
```

`make install` runs `uv sync --all-extras` and installs the pinned `tests/pi_extension/` lockfile so
`pi-extension-test` runs offline inside `make static` to verify Daydream's `pi_extension.ts` wrappers
at the pinned Pi boundary (this does not add `daydream` to `PATH`; see [Quick start](README.md#quick-start)). `make hooks` installs
`pre-commit` (ruff on staged `daydream/` and `tests/`) and `pre-push` (rejects
unsigned commits, then runs `make check`; on an unsigned-commit failure it
prints the exact SSH/GPG signing and re-sign commands).

## Everyday commands and the required gate

Run focused targets from [Makefile](Makefile) during development; bare `pytest`
stays plain without the coverage floor enforced by `make test`.

The required gate:

```bash
make check
```

which runs, in order:

```text
lockcheck install static test coverage-report
```

Push the checked-out PR head from a clean worktree and record the gate result in
the PR's Test Plan. The [required GitHub check](.github/workflows/ci.yml) calls
the same target before merge; every new revision needs its own passing run, and
there is no post-merge test run.

## Conventions

- **Commit messages** — Conventional Commits, e.g. `feat(backends): ...`.
- **History** — keep a linear history; rebase instead of creating merge commits.
- **No caveats** — work is completed and proven, or explicitly in progress; no
  deferred items, "optional" follow-ups, or smoke tests substituted for real
  coverage.

## Versioning and changelog

Daydream follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)
and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). While on `0.y.z`,
still identify breaking changes and migration steps in the PR. Record notable
changes under `CHANGELOG.md`'s `[Unreleased]` (or explain why N/A in the PR
checklist).

A release is one PR that sets the version in `pyproject.toml`, updates
`daydream-atif`'s lockstep `version` and `daydream-review==` pin (`make
package-check` enforces parity), syncs `uv.lock`, and dates its CHANGELOG
section. Merging it triggers [release.yml](.github/workflows/release.yml)
(`scripts/release.py`) to tag `v<version>`, publish the GitHub release, and
queue PyPI publish—never push release tags, create releases, or upload to PyPI
by hand (dispatch the workflow on `main` to retry failures).

## Pull request requirements

### Issue and pull request sizing

Keep every implementable GitHub issue and pull request scoped to **one cohesive
concern** so review completes cleanly in 1–2 rounds:

- **Pull requests.** Aim for `<= 400` net insertions and treat **`~600`
  insertions** (excluding generated lockfiles and recorded fixtures) as a **soft
  guideline, not a rigid cap**. Check `git diff --stat origin/main...HEAD` (or
  `git diff --stat "$(git merge-base origin/main HEAD)"` before committing): do
  not force artificial splits that break cohesion or leave half-wired behavior
  just to hit a line count, but split a branch into sequential or parallel
  sub-PRs (`Part of #<issue>`, final slice `Closes #<issue>`) when it mixes
  unrelated subsystems or cleanly decomposes into standalone slices.
- **GitHub issues.** Aim to scope each implementable issue (`ready-for-agent` /
  task) to one cohesive PR-sized slice (roughly `~600` insertions as a soft
  guideline, not a rigid cap). Multi-subsystem work or large features that
  naturally span independent slices should be filed as a parent tracking issue
  with linked child sub-issues (one per PR, recording `Part of #<parent>` and
  `Blocked by: #<n>`).
- **Review-loop stop-loss.** If a PR still has `Daydream Code Review` findings
  after **3 rounds**, stop patching in place and split or redesign the change
  instead of grinding incremental commits (follow
  [Fix causes, not consequences of earlier fixes](AGENTS.md#fix-causes-not-consequences-of-earlier-fixes)).

Before creating a PR (including a draft) that changes more than 5 files or adds
more than 500 lines, run the
[simplification sweep](.agents/skills/daydream-deadcode-sweep/SKILL.md) in PR
mode after implementation and before validation/publication. An incomplete or
blocked sweep blocks PR creation; record coverage, candidate outcomes, applied
simplifications, and verification in **Test Plan**.

Start every PR (including `gh`/API creation) from
[.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md), using the
[pr skill](.agents/skills/pr/SKILL.md) (the template takes precedence). Link the
source issue, using closing keywords only when fully resolved, and refresh the
checklist and **Test Plan** evidence after every push so they describe the
latest PR HEAD.

## Merge gate

Before merging any PR, verify all three conditions on the latest PR HEAD:

- **Every check succeeded.** Every check on the latest HEAD—including
  `Daydream Code Review`, not just the ruleset-required `check`—must succeed
  (configured skips like `Proof` are acceptable).
- **Local gate is necessary, not sufficient.** Passing `make check`,
  `MERGEABLE` / `mergeStateStatus: UNSTABLE`, or `gh pr merge` succeeding does
  not prove the merge gate passed.
- **Daydream Cloud review succeeded and is settled.** `daydream-review[bot]`
  must complete successfully on the latest HEAD with all findings settled and
  threads resolved. Never resolve a disputed thread to unblock a merge; fix or
  restructure so review passes, or stop and report the blocker for a human
  decision.

## Shared agent skill workflow

- **Issue implementation:**
  [prepare-implement](.agents/skills/prepare-implement/SKILL.md) (read-only
  context capture) → self-contained `/goal` prompt → execute in a fresh branch
  (sweep, `make check`, signed Conventional Commits, PR).
- **Review loop:** Once `daydream-review[bot]` finishes, run
  [fetch-pr-feedback](.agents/skills/fetch-pr-feedback/SKILL.md)
  (`--include-author --include-self`) →
  [receive-feedback](.agents/skills/receive-feedback/SKILL.md) →
  [respond-pr-feedback](.agents/skills/respond-pr-feedback/SKILL.md), stopping
  before merge once the [merge gate](#merge-gate) passes.
- **Curated simplifications & refactors:**
  [publish-improve-finding](.agents/skills/publish-improve-finding/SKILL.md) →
  [create-improve-pr](.agents/skills/create-improve-pr/SKILL.md), or
  [abstraction-hunt](.agents/skills/abstraction-hunt/SKILL.md) to pick and file
  the next refactor issue.
