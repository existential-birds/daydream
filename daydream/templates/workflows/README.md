# Daydream review bot — workflow templates

Three GitHub Actions workflows that turn daydream into a self-hosted PR review
bot: a trusted maintainer requests a review with `@<bot> review`, and the
findings are posted as inline comments by your own GitHub App identity — no
maintainer server, no third-party service. The same trusted-comment path also
serves `@<bot> add sequence diagram` and `@<bot> add flowchart`, which post a
single grounded diagram comment instead of a review.

| File | Workflow | Role |
|---|---|---|
| `daydream-review.yml` | Daydream Review | Phase A — runs the reviewer over the PR head (unprivileged), uploads a `daydream-findings` artifact |
| `daydream-command.yml` | Daydream Command | Gatekeeper — listens for `@<bot> review`, `@<bot> add sequence diagram`, and `@<bot> add flowchart` PR comments and dispatches Daydream Review with the matched command |
| `daydream-post.yml` | Daydream Post | Phase B — fires when Daydream Review completes, validates the artifact, posts findings as your App bot |

All jobs use standard GitHub-hosted `ubuntu-24.04` runners, with no third-party
runner subscription required. Standard runner usage is free for public
repositories; private repositories use their included minutes and applicable
billing ([GitHub runner documentation](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)).

## Install

Do not copy these steps by hand from here — follow one of the two canonical
paths, which install these same files and the same secret/variable names:

- **CLI (recommended):** `daydream setup /path/to/repo --repo OWNER/REPO`
  registers the App, deposits the secrets and the `DAYDREAM_BOT_HANDLE`
  variable, and opens a PR adding these three workflow files. Add `--verify` to
  audit an existing install.
- **Browser-only (no terminal):** see the ordered guide,
  [`docs/self-hosted-bot-setup.md`](../../../docs/self-hosted-bot-setup.md).

The setup guide is the single source of truth for the step-by-step install
(App permissions, the three secrets, the bot-handle variable, and the PEM
download). The sections below document what these workflows *do* once installed.

## Daydream pin

Each Daydream install line — producer (`daydream-review.yml`) and poster
(`daydream-post.yml`) alike, and both in `single/daydream.yml` — installs
`git+https://github.com/existential-birds/daydream@DAYDREAM_RELEASE_COMMIT`.
`daydream setup` replaces the placeholder with the full commit SHA of the release
tag `v<version>` of the Daydream that runs it (an annotated tag is peeled to its
commit), so the bot runs the release that installed it and a moved tag cannot
change the executable code. A build whose version has no release tag (a
development build) refuses to install the workflows. `--verify` compares the
installed files with the templates pinned the same way, so workflows installed by
another release read as customized until `daydream setup` is rerun. For a manual
install, replace each placeholder with the commit on the `^{}` line of
`git ls-remote https://github.com/existential-birds/daydream 'refs/tags/vX.Y.Z*'`.

> **Optional single-file variant:** [`single/daydream.yml`](single/README.md)
> collapses these three workflows into one. It drops the cross-workflow dispatch
> and with it the App's `Actions: read & write` permission. It is a manual-copy
> alternative — `daydream setup` still lands the three-file split.

## Trigger matrix

| Trigger | Path | Notes |
|---|---|---|
| `@<bot> review` PR comment | Command → Review → Post | Comment author must be OWNER / MEMBER / COLLABORATOR; bot comments are ignored; the PR head current at comment time is bound as the approved target |
| `@<bot> add sequence diagram` PR comment (alias `@<bot> add sequence`) | Command → Review → Post | Same trust gate and head binding; runs a diagram-only pass that posts one standalone sequence-diagram comment bound to the approved head, and no findings |
| `@<bot> add flowchart` PR comment | Command → Review → Post | Same trust gate and head binding; runs a diagram-only pass that posts one standalone flowchart comment bound to the approved head, and no findings |
| New commit after approval | Review rejects head drift | Comment the same command again to approve the new head |
| Fork PRs | Same trusted-comment path | The review remains approval-gated and checks out only the approved head |

There is no automatic PR-open trigger. A credential-bearing review runs only
after a trusted comment explicitly approves the current head. Command matching
is case-sensitive and exact: only the fixed token is read out of the comment,
and no comment text ever reaches a `run:` step or a model prompt.

**Private-repo limitation:** on private repositories GitHub may run no
workflows for fork PRs when the "run workflows from fork pull requests" policy
is disabled. Enable the applicable repository policy before using the trusted
`@<bot> review` path for those forks.

## Security model — the privilege split

No single job ever holds both PR code and the App private key:

- **Phase A (Daydream Review)** checks out and analyzes untrusted PR code,
  so it is unprivileged: `contents: read` GITHUB_TOKEN, `ANTHROPIC_API_KEY`
  as its only secret, no App material anywhere. Its output is a passive data
  artifact (`findings.json`), never code.
- **Daydream Command** never checks out code, so it may hold App credentials:
  it mints a short-lived App token with `actions: write` (to dispatch the
  review) plus `pull-requests: write` (to post the 👀 reaction as the bot
  identity, not `github-actions[bot]`). Both writes flow through the App token,
  so the job's default GITHUB_TOKEN is unprivileged (`permissions: {}`). This is
  why the App requests `Actions: read & write` and `Pull requests: read & write`
  — see the setup guide's App-permissions step. The App also requests
  `Issues: read & write` for repositories that enable unattended Improve plan
  publication; none of these review-only workflow jobs request that scope in
  their narrowed runtime token.
- **Phase B (Daydream Post)** holds the App key but only ever checks out the
  base repo's default branch (trusted code). It mints a token with exactly
  `pull-requests: write, contents: read, metadata: read`, downloads the
  artifact, validates it against a strict schema and against the live PR
  (declared head SHA must match — a forged artifact cannot redirect the post),
  and posts. Untrusted values reach shells via `env:` only, never `${{ }}`
  interpolation.

## Dedup limitations (v1)

Re-reviews deduplicate against the bot's own prior comments via hidden
fingerprint markers in each comment body:

- **Exact fingerprint match only.** Identity is file + normalized description
  + sorted anchors + normalized rationale (`compute_fingerprint` in
  `daydream/review_publish/models.py`). A finding whose message drifts between
  runs reads as one stale finding plus one new finding — expect an occasional
  duplicate with rephrased wording.
- **Matched findings are left untouched** — no comment editing.
- **Stale findings are minimized as OUTDATED**, not thread-resolved: GitHub
  App installation tokens cannot call `resolveReviewThread` at this permission
  scope, so the prior comment is collapsed via `minimizeComment(classifier:
  OUTDATED)` instead. The thread itself stays unresolved.
- **A finding that reappears after a human minimized/dismissed it is treated
  as matched** — the bot respects the dismissal and does not re-post.
- **Body-only (non-inline) findings have no thread**; when stale they simply
  stop appearing in the next run's review body.
- **Without GraphQL, stale inline findings stay visible**, with a warning. Behind
  a REST-only proxy, dedup reads REST review comments, which needs `--bot-login` or
  `$DAYDREAM_BOT_HANDLE` because REST has no `viewerDidAuthor`.

Comment format is unchanged from `daydream --comment` — these workflows add
triggers and posting identity, not a new output format.

Review artifacts require current findings schema version 6 with typed terminal coverage. Producer and poster install the same release commit; older schemas are rejected. For states, invocation freshness and output absence, see the [terminal findings contract](../../../docs/runtime.md#terminal-review-findings-contract).
