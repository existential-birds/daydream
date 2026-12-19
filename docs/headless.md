# Headless review

A headless review is a local review that automation can run unattended against a pinned
comparison and read back from versioned files. It is the ordinary review CLI with a pinned
head; there is no separate interface. This page owns its supported options, outputs, schema
versions and exit codes.

```bash
daydream review /path/to/checkout --non-interactive \
  --base main --approved-head-sha "$(git -C /path/to/checkout rev-parse HEAD)" \
  --expected-diff expected.patch --author-description-file description.txt \
  --result-out out/result.json --dump-artifacts out/bundle
```

## Guarantees

When `--approved-head-sha` pins a local review of a checkout in place (no `--branch` or
`--pr-number`, which fetch or ask GitHub):

- **Offline from GitHub.** The run resolves provenance from the checkout only. It makes no
  GitHub API request, runs no `gh` command and needs no GitHub credentials; App credential
  variables are not read.
- **No side effects beyond its outputs.** It posts nothing, never offers or applies fixes,
  creates no commit, branch or tag and leaves `HEAD`, the index and tracked files as they
  were. It writes only the outputs listed below and Daydream's private workspace outside
  the checkout.
- **Pinned comparison.** Daydream reviews the committed head, never uncommitted or untracked
  edits. It refuses, before any model work, a checkout whose `HEAD` is not the approved SHA
  and, with `--expected-diff`, a diff that is not byte-identical to the expected one. The
  result file reports the base, head, merge base and diff it analysed.
- **Frozen author description.** `--author-description-file` binds the file's UTF-8 text to
  the approved head; the reviewer receives it as untrusted author context.
- **Sealed evidence on interruption.** SIGTERM and SIGINT flush in-flight work, seal every
  evidence document, write a `cancelled` result file (with `--result-out`) and exit with code 130.

## Options

| Option | Meaning |
|--------|---------|
| `TARGET` | The checkout to review. Default: the Git repository containing the current directory. |
| `--non-interactive` | Never wait on stdin. |
| `--base REF` | Base to compare against; `origin/REF` is preferred when it exists. Default: `origin/HEAD`, else `main`, else `master`. |
| `--approved-head-sha SHA` | The full commit SHA the checkout's `HEAD` must be; pins the review offline. |
| `--expected-diff PATH` | Refuse unless the analysed diff is byte-identical to `PATH`. Requires `--approved-head-sha`; local review only. |
| `--author-description-file PATH` | Frozen author description (UTF-8, at most 64 KiB). Requires `--approved-head-sha`. |
| `--result-out PATH` | Write the result file. Refused with `--comment`, `--fix` or `--findings-out`. |
| `--ignore-path PATH` | Exclude a path from the analysed diff (repeatable). |
| `--dump-artifacts DIR` | Also merge the run bundle into `DIR`. |
| `--capture-data [DIR]` | Also commit the run record to a local store (default `DIR`: `~/.daydream/dataset`). |
| `--backend`, `--model`, `--reasoning-effort`, `--review-profile` | Model selection, as for any review. |

Existing automation's spellings stay accepted but are hidden from `--help` and `--help-all`:
`--dataset-store DIR` (as `--capture-data DIR`), `--no-capture-data` and `--no-tracing`.

The analysed diff is the bundle's `diff.patch`: `git diff MERGE_BASE HEAD` without external
diff or text conversion, with `a/` and `b/` prefixes, with the review's own outputs
(`.daydream/`, `.review-output.md`) and any `--ignore-path` excluded, decoded as UTF-8
(invalid bytes replaced) with line endings normalized to LF. For UTF-8, LF-only changes
`git diff --no-color MERGE_BASE HEAD` produces the same bytes; otherwise take the expected
diff from an earlier run's `diff.patch`.

## Outputs

| Output | Location |
|--------|----------|
| Result file | `--result-out PATH`, written last, after evidence is sealed. |
| Run outputs | `TARGET/.daydream/`: the evidence documents `runs/<session_id>/evidence.jsonl` and `forks/*.jsonl`, the analysed diff and review artifacts. |
| Review report | `TARGET/.review-output.md`. |
| Run bundle | `--dump-artifacts DIR`: the evidence documents, `diff.patch` (the analysed diff), `review-output.md` and `deep/` review artifacts. |
| Run record | With `--capture-data`: `daydream.run.v6` in the local store; `daydream evidence unpack` materializes its documents. |
| ATIF trajectories | Derived after the run with [`daydream-atif export`](#export-as-atif); never written during it. |

`daydream evidence verify TARGET/.daydream/runs/<session_id>` checks every document's seal.

## Result file

`daydream.review-result.v1` is one JSON object ([`ReviewResult`](../daydream/run_result.py)):

| Field | Value |
|-------|-------|
| `schema_version` | `"daydream.review-result.v1"` |
| `state` | `complete`, `incomplete`, `failed` or `cancelled` |
| `exit_code` | The process exit code (below). |
| `daydream_version` | The producing Daydream version. |
| `session_id` | The run's evidence session, or `null` when the run failed before it opened. |
| `evidence` | `complete` or `partial` capture, or `null` when none was recorded. |
| `analyzed` | `{base_sha, head_sha, merge_base_sha, diff_key, source_id}` for the captured comparison, or `null` before capture. `base_sha` is the requested base commit, `diff_key` the SHA-256 of the analysed diff and `source_id` `null` for a committed head. |
| `reason_codes` | The sealed review's reason codes (why it is incomplete or failed). |
| `findings` | The retained findings, each with its stable `item_uid` ([finding identity](extensions.md#finding-identity)), redacted as evidence is ([local evidence](observability.md#local-evidence)): credentials and the values of secret-named environment variables become markers. |
| `usage` | The sealed review's `prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`, `cache_write_tokens`, `total_tokens` and `cost_usd`, each present when known and equal to the root evidence seal's totals (reasoning and cache-write totals live in `final_metrics.extra`); `total_tokens` is prompt plus completion when both are known; `{}` when no review was sealed. |

## Exit codes

| Code | State |
|------|-------|
| 0 | `complete`, or `incomplete` (findings retained; `reason_codes` say what did not finish). |
| 1 | `failed`: a refused comparison or author description, a configuration or backend failure, or a failed review. A result file that cannot be written also turns 0 into 1. |
| 2 | Invalid options or an unreadable `--expected-diff` / `--author-description-file`: no run starts and no result file is written. A run whose `--trajectory PATH` cannot be written when it ends also exits 2, with a `failed` result file. |
| 130 | `cancelled` by SIGINT or SIGTERM. |

## Versioning

Each format carries its version string: the result file's `schema_version`, each evidence
document's first (`open`) record `schema_version` (`daydream.evidence.v1`; documents
written before the field existed have the same format), and the run record's
`schema_version` (`daydream.run.v6`). [Local evidence](observability.md#local-evidence)
documents the evidence records and the run record that embeds them.

Within a version, records may gain optional fields; readers ignore fields they do not
know. Removing or renaming a field or record kind, changing a field's meaning, adding a
record kind or changing the framing or seal rule ships a new version string with a
breaking changelog entry.

## Export as ATIF

Evaluation frameworks such as [Harbor](https://github.com/harbor-framework/harbor) read
[ATIF](https://www.harborframework.com/docs/agents/trajectory-format) trajectories. The
[`daydream-atif`](../packages/daydream-atif) workspace package converts a finished run
directory, or a `daydream.run.v6` run record (`run-record.jsonl` or `.partial`), reading
only the [documented evidence format](observability.md#local-evidence):

```bash
uv tool install "git+https://github.com/existential-birds/daydream@v<version>#subdirectory=packages/daydream-atif"
daydream-atif export TARGET/.daydream/runs/<session_id> OUT_DIR
```

Install it with uv, at the tag of the Daydream release that wrote the evidence: each
`daydream-atif` release has Daydream's version and pins it, and uv takes that core from the
same tag. `OUT_DIR` receives `ATIF-v1.7` files:

- `trajectory.json`: the root document, with every fork embedded under
  `subagent_trajectories` by fork parentage (a fork whose parent kept no document, under the
  root), so a reader that totals per-step usage, such as Harbor's, counts each model turn once;
- `trajectory.subagent-<id>.json`: each fork as a flat file, where `<id>` is the fork's
  trajectory id made file-safe plus a 16-character digest of the full id. Subagent
  references in the root point at these files.

An export writes nothing if any of its files is already in `OUT_DIR`. It exits 0 and prints
the root path, 1 when the input is not readable evidence or an output file exists, and 2 on
a usage error. Root `final_metrics` keeps Harbor's ATIF top-level totals
(`total_prompt_tokens`, `total_completion_tokens`, `total_cached_tokens`, `total_cost_usd`,
`total_steps`); observed `reasoning_tokens` and `cache_write_tokens` totals stay in
`final_metrics.extra` so Harbor's strict validator accepts them. An unfinished run's
trajectories carry `extra.partial`. Daydream's CI exports
complete, incomplete and cancelled offline reviews and checks every file with Harbor's
trajectory validator and Harbor's usage reader, so an evidence change that breaks the
export fails in its own pull request.
