# Record dataset workflow

Review runs with `--capture-data [DIR]` (default `~/.daydream/dataset`) commit one immutable
`daydream.run.v6` record to the private local store; core `daydream` never uploads.
Publication, download, snapshots, harvest, adjudication, corpus projection and System 1
calibration live in the `daydream-research` workspace package
([packages/daydream-research](../../packages/daydream-research)), installed with
`uv sync --all-extras` in this checkout or `pip install 'daydream-research[hub]'`.
Credentials alone do not enable remote publication; pass an explicit private HF dataset
with `--trajectory-hub-repo` or `DAYDREAM_TRAJECTORY_HUB_REPO` to `daydream-research dataset`.

```bash
daydream-research dataset publish --store RECORD_STORE --trajectory-hub-repo OWNER/REPO
daydream-research dataset download --trajectory-hub-repo OWNER/REPO --revision COMMIT_SHA --output FRESH_STORE
daydream-research dataset snapshot --store FRESH_STORE --observed-before ISO_TIMESTAMP
```

Use the printed snapshot ID for harvest, adjudication, and corpus build. Harvest
appends PR/base enrichment and outcome annotations without rewriting run
evidence. Human run labels append with `daydream-research label`. Per-finding labels append
through the adjudication CLI; use `daydream-research adjudicate --help` for queue and preview
inputs. Queues can be recreated from records and contain no remote checkpoint.

After annotation, publish through the same `dataset publish` command. Download
its exact commit into a fresh store and select a new snapshot with the intended
observe-time and optional valid-time cutoffs. This retains all eligible durable
judgment history. Local queue state is disposable and is not published.

Harvest retains each acquired reply in the finding observation's `reply_captures`
collection, including replies excluded from voting. Each entry carries its exact
`source_reply_id`, source `body_sha256`, content availability, and, when available,
the full `text` with an independently verified `captured_sha256`. Available empty
text is preserved; missing or malformed bodies carry an explicit status and reason.
Available creation/edit times, thread IDs, and source URLs are retained as provenance.
The source hash belongs to the semantic evidence; the captured hash verifies the
retained text. Capture metadata does not participate in the semantic digest.

Finding materialization and adjudication exports also retain these captures when a
human label supplies the effective disposition. Adding captured content to the same
source evidence appends immutable history and keeps matching human judgments valid.
A source reply edit changes the semantic digest and reopens the old judgment. Earlier
snapshot IDs retain their original text and membership. Publish and exact-commit
download preserve complete reply captures through the common dataset workflow;
the existing publication secret scanner checks retained reply text too.

```bash
daydream-research build --store FRESH_STORE --snapshot-id SNAPSHOT_ID \
  --out PROJECTION_DIR/corpus.jsonl
```

Projection is offline. Admission validates captured repository identity and rejects
C5 benchmark holdouts while preserving evidence eligibility and temporal guards.
Dataset builders make permission and licensing decisions using recorded repository,
base/head commit, and diff provenance. Split policies and caps retain deterministic
behavior. Lineage uses `record-snapshot-v2`, retaining snapshot
membership digests and, for downloaded stores, exact HF source provenance.

Publication errors preserve local evidence and emit sanitized diagnostics. Retry
`dataset publish` after resolving transport failures. Conflicting record identities
and corrupt manifests/shards fail closed; never repair them by editing sealed
records. Existing local archives and remote repositories are not migrated or deleted.

Local capture and diagnostic dumps retain raw evidence. Review it before sharing;
a passing publication scan covers only recognized patterns. If credentials are
exposed, record affected run/observation IDs and publication commits without
secret values. Operators decide revocation, rotation, access restrictions, and
remote history remediation. Never edit immutable evidence in place. Private
harvest clones use `DAYDREAM_GIT_TOKEN` through child Git configuration, not URLs.

## Frozen System 1 calibration

Use `daydream-research calibrate-system1 --store FRESH_STORE --snapshot-id SNAPSHOT_ID --recorded`
to score a captured model offline. `--model` selects the requested model ID. Without
`--recorded` the command sends replay inputs to the configured Decisions endpoint.
Replays cannot restore unchanged enclosing source or the original import graph from
a patch alone.

Hosted `daydream.run.v6` records keep optional `system1_triage`,
`system1_challenge_triage` and `system1_cross_assignment` evidence in `findings.value`.
The loader pairs scores with target IDs, claim revisions and decomposed review
plans. Missing or mismatched predictions stay unevaluated. Older snapshots still
support endpoint replay from their available evidence.

The gate reports measure agreement with reviewed findings and independent
challenger verdicts. `finding_outcomes` separately compares claim scores with
decisive accepted or rejected judgments for the same run and finding at the
snapshot cutoffs. These labels describe acceptance. A rejection alone cannot
distinguish a false positive from an accepted risk or a decision to defer a fix.
No calibration command changes live gate settings.

## Stores on Docker Desktop bind mounts

A Docker Desktop (macOS) bind mount can grant a held file lock to another descriptor in the
container. Commits work there: an interrupted write's staged `*.tmp` file is removed only once
it is unlocked and an hour old, so no live write is mistaken for one. The store lock does not
reliably serialize writers or publishers that share such a mount, so keep one writer per store
there, or put the store on the container's own disk and copy it out.

## Separate publication

Hub work never runs inside a review: each review commits its one record to the local
store and never loads stored history. Publish the store separately, by hand or from a
timer such as cron or a systemd timer, with `daydream-research dataset publish --store
RECORD_STORE --trajectory-hub-repo OWNER/REPO`.

Publishers of one store and destination take turns. A publish holds the store lock
only while listing record files, so reviews keep committing while it runs; records
committed after the listing wait for the next publish. Publishers on other stores or
hosts coordinate through the guarded parent commit and retry. A publish reads the
remote `manifest.json`, never remote shards: a record is pending when the manifest lacks
its identity, and a published record is never sent again. Of the local published
records it reads only a run that a pending observation targets.
Its time grows with the manifest's per-record entries and the pending backlog, not with
shard content or stored history. It reads pending records one at a time and commits at
most 64 MiB of shards per commit, each acknowledged by its own receipt once the
manifest read back after the commit matches. Its memory stays within one commit and
one record, plus small per-record name indexes. Already-published records are not
scanned again on publish or download, so a scanner update cannot block either.

A pending record that fails validation or the publication scanner is left out of the
commit, and so is an observation whose run is missing from the local store, refused, or
a local copy that differs from the published run (`run_differs_from_published`); the
other records still publish. The output lists each skipped
record under `skipped` with its kind, identity SHA-256 and error code, and the
command exits 1; `dataset status` then reports `records_skipped` and exits 1 until a
publish skips nothing. A skipped record stays unchanged in the local store, counts as
queued, and is checked again by every publish. Records are immutable, so resolve one
by removing its file, `RECORD_STORE/<kind>/<identity SHA-256>.jsonl`, together with
any observation skipped because it targets that run, after handling the cause, such
as an exposed credential.
