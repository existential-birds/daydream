# Repository workflows

## Pull request checks

[`ci.yml`](ci.yml) supplies the required `check` status for pull requests to
`main` and `master`. It runs the [full local gate](../../CONTRIBUTING.md#everyday-commands-and-the-required-gate)
in one read-only job and uploads `coverage.xml` as `coverage-report`.
New commits cancel superseded runs for that PR.

## Release publication

`release.yml` tags and publishes a release when its release PR merges; the rule
lives in [CONTRIBUTING](../../CONTRIBUTING.md#versioning-and-changelog). It runs
only on `main` pushes that change `pyproject.toml`, and on manual dispatch from
`main`. Permissions are scoped per job: `release` holds `contents: write`,
`build` holds `contents: read`, and `publish` holds `id-token: write` only.

### PyPI publishing

`release.yml` builds and publishes the core `daydream-review` distribution to PyPI
using OIDC Trusted Publishing (no API tokens or secrets):

- **Gating:** `build` runs only when `release` creates a new tag or on a manual
  `workflow_dispatch` from `main` (PRs never trigger `build` or `publish`), checks
  out `refs/tags/<tag>` with caches disabled, validates the version and
  `twine check --strict`, and hands the `dist` artifact to `publish`. `publish`
  waits for a maintainer's approval in the `pypi` GitHub environment (which allows
  `main` only) and uploads with PEP 740 attestations enabled.
- **Retries:** To retry a failed upload, dispatch `release.yml` on `main`.
  `skip-existing: true` makes retries safe if one file already uploaded.
- **No manual uploads:** Never upload distributions to PyPI by hand.
- **Scope:** Only the core `daydream-review` distribution is built and published;
  `daydream-atif` and the other workspace packages are not published to PyPI yet.

## Dependabot dependency updates

`.github/dependabot.yml` keeps dependency updates arriving as small, grouped,
reviewer-friendly PRs across two managed ecosystems:

| Ecosystem | Directory | Notes |
|---|---|---|
| `uv` | `/` | Root workspace dependencies (`pyproject.toml` / `uv.lock`) |
| `github-actions` | `/` | Third-party action pins (see below) |

**Volume bounds.** Both ecosystems run weekly on Mondays (06:00,
`Australia/Brisbane`) with `open-pull-requests-limit: 5` per ecosystem. Each
uses one minor+patch group, so at most one grouped PR each. Commit messages
carry the `chore(deps)` prefix.

**Action bumps are automated.** Every third-party action stays pinned to a full
commit SHA, and the `github-actions` ecosystem raises the bumps.

**Validation gate.** Every dependency PR must pass `make check` before merge —
its lockcheck-first ordering is what catches `uv.lock` / `pyproject.toml`
drift.

**Ownership.** Reviewers are auto-requested via the single-rule `CODEOWNERS`
(`* @existential-birds @anderskev`); no per-path entries were added.
