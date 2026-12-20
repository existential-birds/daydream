# Contributing to Daydream

This guide is for coding agents contributing to Daydream. Read it before
starting work, alongside [AGENTS.md](AGENTS.md), the source of repository guidance.
This document owns the contribution workflow; AGENTS.md owns architecture and
runtime contracts. Update the relevant guidance whenever a change makes it stale.

Start with the [shared agent skill workflow](#shared-agent-skill-workflow):
`prepare-implement` → generate a self-contained `/goal` prompt → execute it.
Use the setup and validation references below during execution, and satisfy the
[pull request requirements](#pull-request-requirements) before requesting review.

## Prerequisites

Verify these prerequisites before running the local gate:

- **Python ≥ 3.14**
- **[`uv`](https://docs.astral.sh/uv/)** — installs and manages the virtualenv and runs every gate tool
- **Claude Code CLI** ([claude.ai/code](https://claude.ai/code)) — the default review backend for running Daydream; the gate does not need it

`make install` only provisions Python dependencies. Backend CLIs (`gh`, Pi, Codex,
Antigravity's `agy`) are feature-specific; the gate needs none of them.

## Setup

From the repo root:

```bash
make install
make hooks
```

`make install` runs `uv sync --all-extras`. All extras are installed on
purpose so the full gate suite runs with every dependency it exercises. Note that, like `uv sync`, this does
**not** put a `daydream` command on your `PATH`; for the runnable CLI, see
[Quick start](README.md#quick-start) in the README.

`make hooks` symlinks two git hooks:

- `scripts/hooks/pre-commit` — a fast commit-time gate that runs ruff on the
  staged Python files (scoped to `daydream/` and `tests/`, linted from the
  index, not the working tree).
- `scripts/hooks/pre-push` — verifies every pushed commit carries a valid
  signature (SSH or GPG), then delegates to `make check`, the full local CI gate.

### SSH signing

The pre-push hook **rejects unsigned commits** and accepts any valid signature
(SSH or GPG). Make sure your commits are signed, e.g. with your SSH key:

1. Configure git to sign with your SSH key, then enable commit signing:

   ```bash
   git config --global gpg.format ssh
   git config --global user.signingkey ~/.ssh/<your-key>.pub
   git config --global commit.gpgsign true
   ```

2. Have your SSH key loaded — `ssh-add -l` must list a key. If it lists
   nothing, run `ssh-add ~/.ssh/<your-key>`.

If the contribution branch contains unsigned commits, re-sign those commits:

```bash
git rebase --exec 'git commit --amend --no-edit -S' HEAD~N
```

where `N` is the number of commits to re-sign.

## Everyday commands and the required gate

The focused targets, all run from the repo root:

| Command | What it does |
|---|---|
| `make lint` | Ruff over the `Makefile` lint paths, configured in `[tool.ruff]` in [pyproject.toml](pyproject.toml) with no grandfathered ignores |
| `make typecheck` | mypy over the `Makefile` typecheck paths, configured in `[tool.mypy]` in [pyproject.toml](pyproject.toml) |
| `make test` | `pytest -n logical` (one worker per logical CPU) with coverage; the branch-coverage floor (`fail_under` in `pyproject.toml`) is enforced here, not in global addopts — a bare or targeted `pytest` run stays plain |
| `make deadcode` | vulture dead-code scan over the package and its tests |
| `make complexity` | `complexipy` cognitive complexity cap with no snapshot allowlist (`[tool.complexipy]` in [pyproject.toml](pyproject.toml)) |
| `make import-lint` | `import-linter` package-boundary, layers and acyclic-siblings contracts (`[tool.importlinter]` in [pyproject.toml](pyproject.toml)) |
| `make arch-lint` | AST anti-slop rules and prod-only `vulture` via `scripts/check_architecture.py` (its baseline `scripts/architecture_baseline.json` is empty) |
| `make coverage-report` | checks that `coverage.xml` exists after `make test`; the measurement + ratchet procedure is in [docs/coverage.md](docs/coverage.md) |
| `make actionlint` | actionlint over `.github/workflows/*.yml` plus the packaged workflow templates |
| `make lockcheck` | `uv lock --check` — fails if `uv.lock` is out of sync with `pyproject.toml` |
| `make package-check` | Build wheel and sdist, verify sdist-to-wheel parity and `twine check --strict`, and install packaged runtimes in a clean venv |
| `make check-naming` | naming-convention check over the repo (`scripts/check-naming.sh`) |

The required gate:

```bash
make check
```

which runs, in order:

```text
lockcheck install static test coverage-report
```

`static` runs `lint deadcode typecheck complexity import-lint arch-lint package-check actionlint check-naming test-scripts` in
parallel (the Makefile's `STATIC_CHECKS`), so the gate pays for the slowest of them.

The pre-push hook verifies commit signatures and runs the complete gate locally.
Push the checked-out PR head from a clean worktree and record that result in
the PR's Test Plan. The [required GitHub check](.github/workflows/ci.yml)
calls the same target before merge. A new revision needs its own passing run.
There is no post-merge test run.

## Testing

Follow the [testing guidance in AGENTS.md](AGENTS.md#testing-standard-mandatory)
when writing, changing, or reviewing tests. Run affected checks during implementation
and the [required gate](#everyday-commands-and-the-required-gate) before publication.
Record commands, results, and any skips in the PR's Test Plan.

The shared pytest harness redirects the home JSONL-store fallback into a per-test
store and replaces the dataset uploader's HF adapter with an offline substitute.
Capture tests should pass an explicit temporary `dataset_store_path`; upload
failure tests should inject an offline adapter. Ambient Hub destinations and
`HF_TOKEN` are removed before each test, so enabling capture in one test cannot
select the operator's dataset or credentials. Production defaults are unchanged.

## Conventions

- **Ruff, complexity, boundaries & AST ratchets** — rules, complexity caps, and import contracts live in [pyproject.toml](pyproject.toml) and `scripts/check_architecture.py`. Every ratchet is at zero debt: no Ruff per-file ignores, no complexipy snapshot, no import-linter `ignore_imports`, no explicit `Any` in `daydream/`, and an empty `scripts/architecture_baseline.json`. Fix a violation instead of allowlisting it.
- **mypy** — configured in `[tool.mypy]` in [pyproject.toml](pyproject.toml), run over the `make typecheck` paths.
- **Dependencies** — declared in `pyproject.toml`; keep `uv.lock` in sync (`uv
  lock`) or `make check` fails at its first step (`lockcheck`).
- **Commit messages** — Conventional Commits, e.g. `feat(backends): ...`.
- **History** — keep a linear history; rebase the contribution branch instead of
  creating merge commits.
- **Staging** — stage explicitly (`git add <path>`), never `git add -A`.
- **Documentation** — update it when your change makes it stale, including
  [AGENTS.md](AGENTS.md) when the agent-facing contract changes.
- **Pull requests** — follow the [pull request requirements](#pull-request-requirements).
- **Git hooks** — run every commit and push with hooks enabled. Never bypass
  hooks with `--no-verify`, environment variables, configuration, or any other
  mechanism, even for pre-existing failures. Fix the failure on the branch and
  retry normally, or report the blocker. A commit or push is complete only after
  the hook-enabled command succeeds.
- **No caveats** — work is completed and proven, or explicitly in progress.
  No deferred items, no "optional" follow-ups, no smoke tests substituted for
  real coverage.

## Versioning and changelog

Daydream follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
Assess changes to public contracts and state the compatibility impact in the PR.
For stable releases, incompatible API changes require a major version, compatible
new functionality or deprecations a minor version, and compatible bug fixes a
patch version. Apply SemVer's initial-development rules while the version is
`0.y.z`; still identify breaking changes and migration steps explicitly.
Change version metadata when release/version work is in scope, keeping package
version declarations and `uv.lock` consistent.

[CHANGELOG.md](CHANGELOG.md) follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Add notable changes under
`[Unreleased]`, using the appropriate `Added`, `Changed`, `Deprecated`, `Removed`,
`Fixed`, or `Security` heading. Describe the impact for users and contributors;
link the issue or PR when available. During a release, move those entries into a
versioned section with an ISO date (`YYYY-MM-DD`), newest release first, and
update comparison links. If a PR has no notable change, explain why the changelog
checklist item is N/A.

A release is one PR that sets the version and dates its CHANGELOG section. The
`daydream-atif` package is released in lockstep: the same PR sets its `version` and its
`daydream-review==` pin to the new version (`make package-check` fails otherwise). Merging
it publishes the release: [release.yml](.github/workflows/release.yml) runs
`scripts/release.py`, which tags the merge commit `v<version>` and publishes that
section as the GitHub release, then builds the core distribution and queues a PyPI
publish that waits for approval in the `pypi` environment. Don't push release tags,
create releases, or upload to PyPI by hand. If publishing fails, dispatch the workflow
on `main` to retry.

## Pull request requirements

### Issue and pull request sizing

Keep every implementable GitHub issue and pull request scoped to **one cohesive
concern** so review completes cleanly in 1–2 rounds:

- **Pull requests.** Target `<= 400` net insertions; treat **`600` insertions**
  (excluding generated lockfiles and recorded fixtures) as a hard ceiling. Check
  `git diff --stat origin/main...HEAD` (or
  `git diff --stat "$(git merge-base origin/main HEAD)"` before committing): if
  a branch exceeds the ceiling or bundles unrelated subsystems, split it into
  sequential or parallel sub-PRs (`Part of #<issue>`, final slice
  `Closes #<issue>`) before pushing.
- **GitHub issues.** Every implementable issue (`ready-for-agent` / task) must
  scope to one PR-sized slice (one subsystem or defect class, expected `<= 600`
  insertions). Multi-subsystem work or anything expected to exceed `600`
  insertions must be filed as a parent tracking issue with linked child
  sub-issues (one per PR, recording `Part of #<parent>` and `Blocked by: #<n>`).
  When starting an existing oversized issue, decompose it into sub-PRs (or
  sub-issues) before implementing rather than shipping a monolith.
- **Review-loop stop-loss.** If a PR still has `Daydream Code Review` findings
  after **3 rounds**, stop patching in place and split or redesign the change
  instead of grinding incremental commits.

Before creating a PR, including a draft, that changes more than 5 files or adds more
than 500 lines, run the [simplification sweep](.agents/skills/daydream-deadcode-sweep/SKILL.md)
in PR mode. Run it after implementation and before final validation and publication.
PR mode covers the files in the PR, plus other files only as needed to finish an
investigation or refactor. A completed sweep may find no worthwhile change; record that
outcome with its evidence. An incomplete or blocked sweep blocks PR creation. Record
coverage, candidate outcomes, applied simplifications and verification in the PR's
**Test Plan**. Full-repository sweeps run only on request.

Every PR must start from [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md),
including PRs created through `gh` or another API. Use the
[pr skill](.agents/skills/pr/SKILL.md) when writing the body; the repository
template takes precedence over illustrative layouts in that skill.

Complete **Summary**, **Motivation**, **Test Plan**, and **Checklist**. Remove
only sections the template explicitly marks optional. Link the source issue
when one exists, using closing keywords only when the PR fully resolves it.

Account for every checklist item before requesting review. Check applicable
items only after verification and put the evidence in **Test Plan**. Keep an
inapplicable conditional item unchecked and append `N/A` with a concrete reason.
An applicable item that is incomplete remains unchecked and blocks readiness for
review; report it as a blocker. Refresh the checklist and evidence after changes
so they describe the latest PR HEAD.

## Merge gate

Before merging any PR, verify the complete merge gate on the latest PR HEAD:

- **Every check is successful.** No check on the latest PR HEAD may be failed or
  pending — not only the ruleset-required `check` status. Every check, including
  `Daydream Code Review`, must succeed; checks configured to skip (such as
  `Proof`) are acceptable. The repository ruleset currently requires only `check`,
  so mergeability alone does not prove the gate passed.
- **Local gate is necessary, not sufficient.** A passing `make check` run
  satisfies the [required local gate](#everyday-commands-and-the-required-gate),
  but `gh pr view` reporting `MERGEABLE` or `mergeStateStatus: UNSTABLE`, or
  `gh pr merge` succeeding, is not evidence that the merge gate passed.
- **Daydream Cloud review succeeded and is settled.** The `daydream-review[bot]`
  review must complete successfully on the latest HEAD with its findings settled
  and its review threads resolved. Never resolve a disputed thread to unblock a
  merge. If you believe a finding is invalid and the review check remains failed,
  either fix or restructure the change so the review succeeds, or stop and report
  the blocker for a human decision.

Refresh check results and review state after the latest push: a new commit needs
its own successful checks. Use the shared review-loop workflow above to collect,
verify, and respond to feedback.

## Where to look deeper

This guide links rather than duplicates; these documents carry the detail:

- [AGENTS.md](AGENTS.md#architecture) — architecture boundaries, runtime invariants,
  and required references for each subsystem.
- [docs/extensions.md](docs/extensions.md) — run modes, step order and the
  `Hooks` customization seam for forks and embedders.
- [docs/coverage.md](docs/coverage.md) — the coverage gate and ratchet
  procedure.

By task:

- Tracing / observability → [docs/observability.md](docs/observability.md)

## Shared agent skill workflow

Use this sequence for a GitHub issue or implementation spec:

1. **Prepare:** invoke [prepare-implement](.agents/skills/prepare-implement/SKILL.md).
   Read the complete source and repository guidance, gather bounded context with
   subagents, and capture the exact base and worktree state. Preparation is
   read-only; leave the checkout, refs, and files unchanged.
2. **Generate the goal prompt:** return one self-contained `/goal` prompt with
   the scope, acceptance criteria, verified baseline, implementation lanes,
   validation, publication, and review-loop requirements defined by the skill.
   The prompt must contain enough context for a fresh session to execute it.
3. **Execute the prompt:** run it in a new session. Recheck repository guidance
   and worktree state, create a new branch from the verified requested base or
   captured HEAD, preserve unrelated work, and implement the goal. Complete the
   [simplification sweep](#pull-request-requirements) when required, validate,
   make signed Conventional Commits with explicit staging, and push with hooks
   enabled. Open a PR following the [PR requirements](#pull-request-requirements),
   then complete the review loop below before reporting merge readiness.

Daydream Cloud reviews each PR as `daydream-review[bot]`. Once it finishes, collect
all reviewer and bot feedback with
[fetch-pr-feedback](.agents/skills/fetch-pr-feedback/SKILL.md)
(`--include-author --include-self`), then verify, fix and reply with
[receive-feedback](.agents/skills/receive-feedback/SKILL.md) and
[respond-pr-feedback](.agents/skills/respond-pr-feedback/SKILL.md). Report merge
readiness only when the [merge gate](#merge-gate) passes on the latest PR HEAD:
every check succeeded, the Daydream Cloud review completed successfully with its
findings settled, and every review thread is resolved. The workflow stops before
merging.

For a curated simplification, use
[publish-improve-finding](.agents/skills/publish-improve-finding/SKILL.md) to capture
the opportunity and provenance, then
[create-improve-pr](.agents/skills/create-improve-pr/SKILL.md) when asked to publish
its implementation. These specialized workflows preserve discovery and benchmark
evidence; they are separate from ordinary issue implementation.

To choose the next codebase-improvement item, run
[abstraction-hunt](.agents/skills/abstraction-hunt/SKILL.md). It finds and verifies
the one abstraction most worth eliminating and files a refactor issue for the
workflow above.

## Where the agent guidance lives

Repository architecture and runtime guidance — invariants, backend protocol,
budgets, and artifact boundaries — lives in [AGENTS.md](AGENTS.md). Reusable agent
workflows live under `.agents/skills/`; the [.gitignore](.gitignore) allowlist
tracks the shared skills linked above. Keep detailed workflow procedures in their
skills rather than duplicating them here. If your PR changes a contract described
in AGENTS.md, update it in the same PR.
