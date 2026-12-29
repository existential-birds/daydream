# Agent guidance

Read [CONTRIBUTING.md](CONTRIBUTING.md) for contribution workflow, validation, SemVer/changelog, and PR/merge gates; read [Makefile](Makefile) and [pyproject.toml](pyproject.toml) for targets/settings, and [README.md](README.md) for the product surface.

## Never bypass Git hooks

Run every commit and push with hooks enabled. Never use `--no-verify`, hook-disabling environment variables, configuration, or another mechanism that skips verification, even for pre-existing failures. Fix the failure on the current branch and retry normally, or report the blocker. Sign commits and stage only related paths explicitly. A commit or push is complete only after the normal hook-enabled command succeeds.

## Implementation standard (mandatory)

Build the smallest cohesive implementation that satisfies the required behavior. Reuse fitting owners, validators and fixtures; consolidate duplicate logic and remove superseded code as part of implementation. Add an abstraction only when it simplifies callers or enforces a distinct contract.

Before committing or requesting review, consult the [issue and pull request sizing guidance](CONTRIBUTING.md#issue-and-pull-request-sizing) (PR line counts are soft guidelines, not rigid caps; prefer one cohesive, complete slice over artificial splits) and inspect the full base-to-head PR diff, including tests, docs and support files. Remove redundant plumbing, repeated setup and duplicated prose while preserving independent behavior and failure-path proof.

Keep each documented rule in one authoritative home and link to it elsewhere. Simplicity is part of completion. PR descriptions should explain final behavior and validation, with routine cleanup and implementation history left out of the summary.

### Fix causes, not consequences of earlier fixes

Root-cause fixes are mandatory; patches, workarounds, and defensive hacks are never acceptable. When a failure, edge case, or review finding traces back to a guard, limit, budget, retry, lock, wrapper, or check that an earlier change added, ask first whether that mechanism still needs to exist and delete or simplify it before adding anything else. A new mechanism whose only purpose is to protect, predict, or work around another one—or a speculative cross-module wrapper, precedence layer, or extra helper invented to satisfy a file line cap or silence a review comment—is a pileup: remove the root cause instead. Check each constraint once, where it is actually observed, and give each fact one owner.

### Enforceable contracts only

Every contract and invariant—including cross-service boundaries, rolling-deploy compatibility, and concurrency or lock ordering—must be mechanically enforced by types, database constraints, shared versioned schemas, or static/CI guards. Never rely on comments, docstrings, ADRs, or prose docs as the sole enforcement mechanism for a contract or invariant: where module docstrings or reference docs (such as the subsystem references below) summarize architecture for orientation, live code, schemas, guards, and tests remain authoritative and must enforce the rule directly. Do not write comments solely to guard an invariant or restate code, and do not author new ADRs or amend existing ADRs unless explicitly requested by the user.

## Validation

```bash
make check      # lockcheck + install + static + test + coverage-report (the gate)
```

The pre-push hook checks signatures and runs this gate ([setup and focused checks](CONTRIBUTING.md#everyday-commands-and-the-required-gate)); merging also requires the full [merge gate](CONTRIBUTING.md#merge-gate). Follow [the coverage ratchet](docs/coverage.md) without lowering it. Every static ratchet is at zero debt (no Ruff per-file ignores, complexipy snapshot, import-linter `ignore_imports`, explicit `Any` in `daydream/`, or architecture-baseline entries): fix a violation instead of allowlisting it.

## Testing standard (mandatory)

There is one suite and one gate. `make check`, as the pre-push hook runs it, has a budget of under 2 minutes on a typical cloud container with a cold Docker cache, and every test runs in every gate. Keep the gate inside that budget by running fewer tests: never with skip markers, opt-in flags, a fast subset, a CI-only tier, or diff-based selection.

- **Deterministic tests only.** A test gives the same result on the same code regardless of machine speed, load or order. It waits only for an event it can observe and never depends on how long work takes: no fixed sleeps, and no timeout that decides whether the test passes. A timeout only guards against a hang. When a test must cover a race, it forces each ordering explicitly. A test that fails once on unchanged code is a bug: find the cause, reproduce it and fix it before pushing. Never re-run until green, raise a timeout, or call a failure a flake.
- **Slowness is a deletion reason.** A test that does not fit the gate's time budget is deleted or replaced with a faster one.
- **Overlap is a deletion reason.** If another test already covers the same branches of our code, the duplicate goes. Merge a unique assertion into the keeper first.
- **Architectural fixes only.** Put assertions where the contract is owned: renderer, prompt, and telemetry details normally belong in their component tests; end-to-end tests usually cover wiring and observable outcomes. If an integration test duplicates a component detail, verify that the owner test actually covers the same failure, then move any unique coverage to it and delete the duplicate; keep integration checks for composition component tests cannot prove. Do not drop unique behavior to reduce LOC or test count. Recheck each review finding against current HEAD before editing; fix valid gaps at the owning boundary and rebut stale findings with evidence instead of churning tests. Test names and docstrings should match what the test actually checks.
- **No tests of third-party code.** Docker, package managers, Harbor, and SDK or CLI behavior are not ours to prove. Test the files we generate and the arguments and output we own at that boundary.
- **Test doubles are observation seams.** Before removing or weakening an assertion that inspects a fake, spy, recorder, or harness patch, trace every production boundary that double replaces and confirm a surviving assertion still observes each one. Blocking one seam (for example HTTP transport) does not prove another patched seam (for example a `gh` subprocess fake) is unused.
- **Additions must earn their place.** Follow [Writing tests](#writing-tests). Changes are net-neutral or negative in test count unless they add a new contract.

Choose the test boundary that owns the observable behavior or independent contract. Unit, integration, and end-to-end tests are valid choices according to the behavior and risk. Real filesystem, Git, and event-loop behavior belong in the one proof of a contract that depends on them, not in every variant of that contract. Use the [test-audit skill](.agents/skills/test-audit/SKILL.md) for test changes and address its findings; its [retention bar](.agents/skills/test-audit/SKILL.md#retention-bar) names the contracts to prove once. This section is authoritative when a skill repeats conflicting or older testing requirements.

## Architecture

One committed-review program reviews the whole change (fixing is [selected explicitly](docs/runtime.md#validation-and-repair)), recording local OpenTelemetry evidence for `daydream-research` and Harbor ATIF export. `daydream-improve` requires Claude for every model phase because it needs the snapshot-root tool boundary.

```text
cli.py / commands/ → RunSpec → runner.run(spec, hooks) → deep/orchestrator.run_review
                                                    → FlowMode.run (plugins, e.g. daydream_improve)
orchestrator steps → fix/ (fix loop) → agent.run_agent() → Backend.execute()
```

These boundaries matter across subsystems; module docstrings carry finer detail:

| Owner | Responsibility |
|-------|----------------|
| `run_spec.py`, `repo_config.py` | The frozen run request (`RunMode` tagged unions, `ModelPolicy` precedence) and strict repository policy parsed once |
| `runner.py`, `run_session.py`, `run_artifacts.py` | Workspace/identity resolution and mode dispatch, the resolved `RunSession` and backend pool, recorder lifecycle |
| `hooks.py` | The one customization seam: frozen `Hooks` passed to `runner.run` |
| `deep/`, `packages/daydream-improve` | Orchestrators calling their steps in order; typed run state in `deep/review_state.py` and `daydream_improve/state.py`. Plugin flows subclass `run_spec.FlowMode` and register commands under the `daydream.commands` entry-point group; core never imports them |
| `fix/`, `remote_ci/` | The fix loop behind the fix gate (`fix/loop.py`), confinement, test-and-heal, `commit_push` with one `TreeGuard`; exact-SHA remote CI as typed observations and outcomes. `fix/` never imports `deep/` |
| `agent.py`, `agent_attempt.py`, `agent_stream.py`, `retry.py` | `run_agent` and its attempt ladder, the `AgentOutcome` union and result selection, the one retry policy |
| `committed_review*`, `review_*.py`, `system1*.py` | Explicit committed-review request/result and its typed records; `review_engine` state with `review_admission` (semantic claim revisions, mandatory fresh challenge), `review_scheduler` flat attempts, `review_enrichments` judges, `review_diagram` grounded sequence diagrams, `review_planning` planning, `review_sealing` sealing and `review_output`; optional advisory System 1 behind `review_system1_hooks` |
| `backends/`, `packages/daydream-backend-*` | The common `Backend` / `AgentRequest` / `AgentEvent` contract, the one `SubprocessJsonlDriver`, the shared loopback host endpoint and `ToolPolicy`; out-of-tree adapters register under the `daydream.backends` entry-point group |
| `evidence/`, `observability/` | Typed local evidence records, the attempt accumulator and usage billing; per-run tracing as a one-way `TraceSink` projection |
| `artifacts/`, `workspace.py` | Private workspace root and lock, run sessions, parking/publication/retention, and operational worktrees |
| `git/` | The Git subprocess boundary (`GitRepo`), the one `IsolatedRepo` snapshot engine, worktree state, and the httpx `GitHubClient` |
| `review_publish/`, `diff_parser.py`, `findings.py`, `reconcile.py` | One `ReviewFinding` model and its placements, the one unified-diff parser, the findings handoff artifact, prior-comment reconciliation and review publication |
| `run_record/` | The typed `daydream.run.v6` wire format (`model`), streaming JSONL and the run-shard store protocol (`stream`), and local/hosted capture with producer provenance (`capture`) |
| `packages/daydream-research` | Offline record store, Hub exchange, harvest, adjudication, corpus projection and System 1 calibration; depends on core one way (import-linter enforced) |

### Runtime invariants

- Review search guidance is shared in `prompts/grounding.py`. `run_agent` appends it to every search turn and chooses the shell-free read-only variant (Pi, Antigravity) there; composed prompts do not embed it, so quoted text cannot displace or rewrite it. Use relevant roots and tracked plus nonignored untracked file sets; named ignored-file expansion requires a concrete reason. `daydream search` owns the bounded no-rg fallback in `daydream/commands/search.py`; the guidance and the read-only Bash allowlist name it through the running interpreter.
- `git/github.py` resolves provenance locally (explicit `pr_repo`, then `GH_REPO`, a `gh-resolved` remote, `upstream`, `origin`), admitting only unambiguous github.com identities. The App session binds token minting, refresh, and GitHub routing to that identity. All GitHub reads and writes go through `GitHubClient` (REST, plus GraphQL only for thread minimization); `gh` runs only for `gh auth token` and `gh secret set`. CLI-requested branch PR discovery uses session auth on the original checkout before detached workspace creation; direct runner callers retain flow-owned PR discovery. Review publication is REST-only, so it survives a refused GraphQL endpoint.
- Call agents through `agent.run_agent()`, never directly through a backend/SDK from steps. Fan-out uses parallel calls under `anyio.CapacityLimiter(effective_fanout_concurrency(ceiling, backend))` and `evidence.lifecycle.fork_scope` for sibling evidence documents, not SDK `agents=`.
- Before changing `committed_review*`, read [its runtime contract](docs/runtime.md#committed-review-requestresult) for claim revisions, mandatory fresh challenge, native configuration ownership and sealed output.
- Keep changing budgets, pacing, and progress state authoritative on the host. Do not send orchestration nudges as user messages, including SDK custom messages that serialize as user turns. Put stable policy in system/developer instructions; when a model decision needs current state, provide an existing bounded read-only lookup and explain when to use it. Host enforcement must not depend on polling. Preserve genuine user turns and the native assistant/tool conversation history.
- Record evidence only through `evidence/` ([local evidence](docs/observability.md#local-evidence)); observability projects it one way and `evidence/` never imports `observability/`. ATIF export is the `daydream-atif` workspace package, released in lockstep with core: it reads only [the documented format](docs/observability.md#local-evidence), never imports `daydream`, and core never imports it (import-linter enforced). Harbor is a test-only dependency of its [export contract](docs/headless.md#export-as-atif).
- Resolve the private artifact owner once and pass the same owner/session through workspace, recorder, and orchestrators. Route generated files through that session; join writers before freezing evidence, then bundle/capture/publish. Refuse a competing tree rather than overwrite it. Use sanctioned exact inputs or bounded inline contents without broadening backend read roots or reconstructing public paths.
- `item_uid` identifies a finding and integer `id` is its renumberable display position ([finding identity](docs/extensions.md#finding-identity)). Preserve identities through rewriting; content fingerprints answer similarity, not identity.
- Compute diff keys and coverage from the full captured patch (`ReviewInput.snapshot_diff`).
- Preserve admitted findings and truthful incomplete coverage on review failure. Validate submitted source references atomically against frozen side/range identities. Correspondence is not proof of understanding, reads or checks. Canonical test readiness gates accepted fixes before verify/FIX work; model prose or unresolved command candidates cannot authorize tests or publication.
- Annotation history belongs in LocalRecordStore observations.

### Backend changes

Read the protocols in [backends/__init__.py](daydream/backends/__init__.py) and the adapter being changed, plus [lifecycle evidence](docs/observability.md#codex-lifecycle-evidence) and the relevant contracts below.

- Keep adapters and their SDKs lazy, per [the common package contract](daydream/backends/__init__.py) and [its fresh-process proof](tests/test_backend_lifecycle.py).
- Attempt cancellation closes only that invocation's stream; backend-wide cancellation belongs to run shutdown. Preserve terminal metrics on errors.
- Codex success requires the latest public turn to complete, stdout EOF, and an independently observed zero exit. Preserve bounded terminal drain, process reap, and cleanup; repeated terminal events cannot extend the tail allowance or charge usage twice. Postterminal expiry prohibits replay of a possibly completed mutation.
- Preserve Claude's dangerous-command/background-Bash guards for ordinary turns and its deny-by-default snapshot-root guard for Improve, which permits no Bash. Every guard is one declarative `ToolPolicy` (`backends/policy.py`) evaluated to `Allow | Deny`. Host tools add only exact `mcp__daydream__*` names to the read-only guard, never a wildcard. SDK hooks fail open, so every hook returns a decision and never raises ([Claude host tools](docs/runtime.md#claude-host-tools)). Background Bash cannot report after the host stops consuming the completed turn. Keep the SDK pin at least `0.2.111` for cancellation-safe subprocess teardown.
- Codex host tools change only an invocation that carries a binding: additive `-c` overrides and child environment, never the Codex home. Keep the loopback server required, authenticated and approved for its own tools only, its secret out of argv and prompts and blanked in the shell environment, and the user's proxy exemptions intact. Codex-owned tools cannot be denied before they run; keep charging them after acceptance ([Codex host tools](docs/runtime.md#codex-host-tools)).
- Antigravity (the `daydream-backend-antigravity` workspace package) never runs `agy`'s default agent: every invocation selects its own agent file and deny-by-default hook from a private per-run directory. The guard never silently allows (it denies or exits non-zero), and the host-tool bearer exists only in that directory ([Antigravity host tools](docs/runtime.md#antigravity-host-tools)).
- No turn limits; bound invocations with the host ledger's absolute deadline and tool limit ([budget ledger](docs/runtime.md#budget-ledger)). Read defaults from `config.py` and `retry_policy_from_environment` in `retry.py`.
- Adapters emit native events; `agent_stream.py` selects final-turn output and the committed-review program admits review results through host tools. Retain raw events as evidence. Report transport gaps only from public evidence; never invent missing tool calls or invocation-wide coverage warnings.

## Read before changing a subsystem

| Change | Required reference |
|--------|--------------------|
| Run modes, step order, hooks, configuration | [Customization and flow contract](docs/extensions.md), [repository policy](daydream/repo_config.py); defaults in `config.py`, precedence in `run_spec.ModelPolicy` |
| Headless review options, result file, exit codes, format versions | [Headless review](docs/headless.md); `run_result.py` owns the result file |
| Review program, host tools, budgets/retries | [Committed review](docs/runtime.md#committed-review-requestresult), [review assignments](daydream/review_stage_inputs.py), [budget ledger](docs/runtime.md#budget-ledger), [retry policy](daydream/retry.py) |
| Finding identity | [Finding identity](docs/extensions.md#finding-identity), [built-in flow steps](docs/extensions.md#built-in-flows-and-steps); `review_result.py` owns item identity |
| Fix, verify, test, commit, remote CI | [Flow gates](docs/extensions.md#built-in-flows-and-steps), [validation contracts](docs/runtime.md#validation-and-repair), [repair turns](docs/extensions.md#repair-turns-test-step) |
| Artifacts, sanctioned inputs, recovery | [Working artifact paths](docs/extensions.md#working-artifact-paths), [artifact contracts](docs/runtime.md#artifacts-and-recovery), [terminal findings](docs/runtime.md#terminal-review-findings-contract) |
| Tracing, timing, billing | [Observability](docs/observability.md); tracing is operator-controlled and owns a per-run provider, never a global provider or `Traceloop.init()` |
| Improve audit/plans | [Improve implementation](packages/daydream-improve/src/daydream_improve/), [Improve flow](docs/extensions.md#improve); `daydream_improve/services.py` owns service discovery |
| Capture, harvest, adjudication, dataset publication, corpus projection | [Research](README.md#research), [record dataset workflow](docs/runbooks/record-dataset.md); preserve immutable evidence, repository provenance, and C5 benchmark isolation |
| Bot/workflow publication or CI policy | [Packaged workflows](daydream/templates/workflows/README.md), [self-hosted bot](docs/self-hosted-bot-setup.md), [pull request checks](.github/workflows/README.md#pull-request-checks) |

## Writing tests

Write a test only when it passes every step:

1. **Name the bug.** It must be realistic, hurt a user or operator, and slip past
   every type, guard and existing test. If you can't name one, don't write the test.
2. **Take the expected result from the requirement,** never from reading the code.
3. **Go in through the public entry point** and check what the caller or other
   system receives. Fake only what we don't control, such as the network or clock.
4. **Break the exact branch it covers.** The test must fail on its own assertion.
   Then restore the code and see it pass.
5. **Refactor-proof it.** A change that keeps behavior must not break the test.

Extend an existing test before adding one. Never add a test to satisfy or pre-empt
a review comment. For each new test, give the bug and the step 4 failure in the PR.

## Before opening a PR

This section wins where another rule or skill disagrees.

1. **Agree what it must do** in a few plain lines, then pick the smallest design.
   Use existing tools and libraries before writing your own.
2. **Run the real thing** and put the result in the PR. Tests alone don't count.
3. **Review it locally until it's clean,** on a subscription, not paid tokens:
   `env -u OPENROUTER_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_API_KEY DAYDREAM_SYSTEM1_ENABLED=0 daydream review --backend claude --base origin/main --non-interactive`.
   Check each finding against the code. Fix its cause and every other place with
   the same mistake, then run it again.
4. **Redesign when fixes cause new findings.** Shrink or delete code. Never add a
   guard or a test to quiet a finding.
5. **Open the PR only when a local run has no real findings left.** The hosted
   review costs money and should only confirm the result.

**Changes that only touch `.md` files** skip steps 1 and 2, test gates and push
hooks (`--no-verify` is allowed for these alone). Never touch code to get one through.
