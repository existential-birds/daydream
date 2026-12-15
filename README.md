# daydream

<p align="center">
  <a href="https://pypi.org/project/daydream-review/"><img alt="daydream-review on PyPI" src="https://img.shields.io/pypi/v/daydream-review?style=for-the-badge&amp;label=PyPI%20%C2%B7%20daydream-review&amp;logo=pypi&amp;logoColor=FFD64D&amp;labelColor=16132B&amp;color=FFD64D"></a>
  <a href="https://github.com/existential-birds/daydream/actions/workflows/ci.yml"><img alt="CI on main" src="https://img.shields.io/github/actions/workflow/status/existential-birds/daydream/ci.yml?branch=main&amp;style=for-the-badge&amp;label=CI&amp;logo=githubactions&amp;logoColor=white&amp;labelColor=16132B"></a>
  <a href="https://doi.org/10.5281/zenodo.21614348"><img alt="Cite Daydream on Zenodo" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21614348-FFB476?style=for-the-badge&amp;logo=zenodo&amp;logoColor=FFB476&amp;labelColor=16132B"></a>
  <br>
  <a href="https://daydream.tools/docs"><img alt="Daydream CLI documentation" src="https://img.shields.io/badge/Docs-daydream.tools-64D9FF?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=64D9FF&amp;labelColor=16132B"></a>
  <a href="https://daydream.tools/how-it-works"><img alt="Interactive walkthrough" src="https://img.shields.io/badge/How_it_works-8BB9FF?style=for-the-badge&amp;labelColor=16132B"></a>
  <a href="https://github.com/existential-birds/code-review-benchmarks"><img alt="Code review benchmarks" src="https://img.shields.io/badge/Benchmarks-FF90CC?style=for-the-badge&amp;logo=speedtest&amp;logoColor=FF90CC&amp;labelColor=16132B"></a>
  <a href="https://github.com/existential-birds/daydream/blob/main/LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache_2.0-E39DFD?style=for-the-badge&amp;logo=apache&amp;logoColor=E39DFD&amp;labelColor=16132B"></a>
</p>

```text
Set up https://github.com/existential-birds/daydream for this repository.
Read its README and CLI help, install Daydream with uv and Python 3.14+,
and help me authenticate a supported backend (Claude by default, or Codex
or Pi). Run a report-only review with daydream review against the
intended base branch. Show me the findings and where the run evidence was saved.
```

Daydream is an open-source CLI for agentic AI code review of Git changes. It
can also fix findings, run tests, and record local
[OpenTelemetry](https://opentelemetry.io/) evidence of every agent interaction for
research toward an open-weight code-review model; benchmarks export it as
[ATIF](https://www.harborframework.com/docs/agents/trajectory-format) trajectories.
Read the [CLI documentation](https://daydream.tools/docs) and the interactive
[how Daydream works](https://daydream.tools/how-it-works) walkthrough on
[daydream.tools](https://daydream.tools); review quality is measured in public on
AACR-Bench and ReviewBench in
[code-review-benchmarks](https://github.com/existential-birds/code-review-benchmarks).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14+. The PyPI distribution is
`daydream-review`, which installs the `daydream` command:

```bash
uv tool install daydream-review
# If daydream is missing from PATH: uv tool update-shell, then restart your shell.
```

Backends:

- **Claude** (default): installed via `claude-agent-sdk`, which uses its bundled
  [Claude Code](https://claude.ai/code) CLI when available for your platform and falls
  back to a `claude` binary on `PATH`. Authenticate Claude Code or set `ANTHROPIC_API_KEY`.
- **Codex** / **Pi**: separate CLIs (`codex` or `pi`) that you install and sign into yourself.
- **PR comments (`--comment`)**: require an authenticated [gh](https://cli.github.com/) CLI.

### From source

```bash
git clone https://github.com/existential-birds/daydream.git
cd daydream
uv tool install --editable .
# Optional: add the repository audit and handoff-plan command (`daydream improve`).
uv tool install --editable . --with-editable packages/daydream-improve
```

## Review code

```bash
daydream review                              # report on the Git repository you are in
daydream review /path/to/project             # report only
daydream review --comment /path/to/project   # post inline PR comments
daydream review --fix /path/to/project       # review, offer fixes, test, commit and push
daydream review --backend codex --base main /path/to/project
```

A review ends with findings; only `--fix` [selects fixing](https://github.com/existential-birds/daydream/blob/main/docs/runtime.md#validation-and-repair),
and `--yes` answers its gates. One reviewer covers the whole change and challenges
every finding in a fresh context before reporting it; it needs a backend with native
host tools (Pi, Claude or Codex). `daydream --help` lists the commands and common options;
`--help-all` adds configuration and advanced flags.
Reports land in `.review-output.md`; evidence for the [newest runs](https://github.com/existential-birds/daydream/blob/main/docs/runtime.md#artifacts-and-recovery) in
`.daydream/runs/<id>/` (`daydream evidence verify` checks it).
Report-only local review uses the captured net base-to-final-working change,
including nonignored untracked files. PR comments exclude local edits and use a
[pinned committed subject](https://github.com/existential-birds/daydream/blob/main/docs/runtime.md#captured-local-source).
Wait for finalization before reading artifacts. Incomplete reviews retain findings
and are labeled incomplete. `daydream setup` installs a self-hosted GitHub bot.
For unattended automation, a [headless review](https://github.com/existential-birds/daydream/blob/main/docs/headless.md) pins the head, runs
offline from GitHub and writes a versioned result file with documented exit codes;
[`daydream-atif export`](https://github.com/existential-birds/daydream/blob/main/docs/headless.md#export-as-atif) turns a finished run into ATIF
trajectories for Harbor and other evaluation frameworks.

One checkout runs one active review at a time because its
[artifact workspace lock](https://github.com/existential-birds/daydream/blob/main/docs/runtime.md#artifacts-and-recovery) covers the whole session.
Wait for the active review to finish, or run concurrent reviews or backends on the same
branch from a separate `git worktree`:

```bash
git worktree add --detach ../project-codex HEAD
daydream review --backend codex --base main --dump-artifacts /tmp/codex-artifacts ../project-codex
```

`git worktree add --detach ../project-codex HEAD` checks out committed `HEAD` (not
uncommitted or untracked edits), so commit or copy local changes first if you want a
concurrent worktree review to cover the same diff.

## Research

Add `--capture-data` to retain immutable run records locally. Capture is opt-in;
records contain raw evidence. Publication to an explicitly selected private Hugging Face
dataset, harvest, adjudication, corpus projection and System 1 calibration run offline
through the `daydream-research` command from the
[daydream-research](https://github.com/existential-birds/daydream/tree/main/packages/daydream-research) workspace package.
For agents working on data or experiments: [dataset workflow](https://github.com/existential-birds/daydream/blob/main/docs/runbooks/record-dataset.md).
