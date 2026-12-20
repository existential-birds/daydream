# Test-pruning campaign

Campaign mode audits one subsystem's entire test surface in a coherent change
(one owner boundary per PR): for example deep-review publication, backend
transport, archive/corpus storage, or Improve planning. The value bar, retention
bar, coverage evidence, and validation in [SKILL.md](SKILL.md) apply throughout.
Preservation outranks any requested line-reduction target: the ledger determines
what is safe to remove, and an unmet target is reported as a shortfall rather
than pursued by deleting assertions. Advance only when each step's completion
criterion is met. The product-defect procedure in step 7 applies as soon as a
failure is discovered; use it before cutover for baseline failures that block
the lane. Unresolved failures and unavailable required proof remain explicit
blockers.

## 1. Baseline

Pin the base SHA and record checkout state, production/test/support line counts,
collected pytest nodes, an assertion inventory for every in-scope test declaration
(AST extraction or the committed diff), and each in-scope file's baseline results.
Record any requested LOC target as an outcome to report, never as a pruning quota.
Account for passed, failed, skipped, and uncollected cases, including parameter
rows. Record the environment and prerequisites for live CLI, GitHub, and Docker
cases.

Use an isolated checkout when the working tree has unrelated edits. Preserve a
separate failure list with reproduction commands; baseline failure is not
evidence that a test is stale. Collect wall time and setup/call/teardown durations
under fixed workers and coverage settings, because the gate's time budget applies.

Done when every in-scope file has a baseline result or explicit prerequisite
blocker, the assertion and node inventory is captured, and the baseline can be
reproduced. Resolve required blockers before cutover; unavailable live proof stays
visibly unverified.

## 2. Lanes and inventory

Partition by production owner, not filename prefix. Scope comes from the complete
base-to-head changed-test list and the full inventory, never from a
line-reduction target. Deep-review lanes might cover runner/workspace, review and
adjudication, fix authorization, quality and remote CI gates, findings
publication, and shared recording/artifact lifecycle. Backend lanes distinguish
transport parsing, event normalization, invocation lifecycle, and shared
recording; a case repeated per adapter over shared handling is a duplicate.

Include subsystem cases in `tests/contract/`, CLI/integration suites,
`tests/harness/`, fixtures, packaged workflow/sandbox tests, and applicable
live/QA scenarios. Give shared files one owner and associate each scenario
within mixed files with its lane. Ship one owner-boundary lane or cohesive
bounded group per PR; split a multi-lane campaign into sequential PRs before
cutover so the complete preservation review and repository review can inspect
every change.

Done when every owned file and scenario is inventoried, every test declaration
has exactly one lane, and shared support has a designated owner.

## 3. Read-only ledger per lane

Assign bounded read-only agents when delegation is available. Each agent reads
every assigned test and parameter table, fixture dependencies, production
owners, entrypoints, callers, history, and CI routing. Record a written ledger
with the [candidate evidence](SKILL.md#discovery-and-evidence) and one mark per
test declaration. A parametrized declaration may share a mark only when all
rows have the same disposition; otherwise mark rows separately.

| Mark | Required evidence |
| --- | --- |
| `R` — retain | Contract and credible bug caught; record a file move here too. |
| `F` — fix assertion | Contract retained and the vacuous/misdirected assertion to repair. |
| `C` — consolidate | Named keeper assertion(s) absorb every removed assertion with equivalent inputs and failure evidence before deletion. |
| `D` — delete | Exact duplicate proof with named keeper assertion(s), or evidence no meaningful contract depends on it. |

Retention is the default. Judge executed paths and assertions, not names. For each
`C` or `D`, list every removed or changed assertion and its keeper mapping or
exact-duplicate proof. A coverage-arc subset proves execution only and cannot
justify deleting a test or narrowing an assertion. For instance, asserting no
published comment after a failure is vacuous if the fixture never permitted
publication even on success. Verify that the positive control reaches it.

Done when every declaration/row has a mark and evidence, and every changed or
deleted assertion is mapped to a named keeper assertion or retained.

## 4. Layer plan per lane

Review the ledger in a second read-only pass to identify redundant layers.
Name the keeper for each contract and unique cases to move. The ledger and
assertion mappings determine scope; a requested LOC target does not narrow the
preservation bar. Choose the boundary that owns the observable behavior or
independent contract, using unit, integration, or end-to-end tests according to
behavior and risk. Exercise the orchestrator, registry, recorder, or store when
its behavior is the contract; script external boundaries as needed.

Map each retained contract to its keeper. When a contract depends on real
filesystem, Git, or event-loop behavior, its one keeper exercises them; a helper
test that omits them cannot replace that proof. Identify removable production
seams separately from legitimate extension/external/fault-injection boundaries.

Done when each lane names retired files/layers, a keeper assertion mapping per
removed assertion/contract, support/seam changes, and validation commands.

## 5. Cutover

Apply plans lane by lane. Workers own disjoint files, are told they are not alone
in the repository, and must preserve others' edits. Serialize shared conftest,
harness, and support changes through their designated owner. Preserve isolated
Git/artifact/archive roots, environment cleanup, recorder ContextVars, real
SQLite behavior, and cancellation teardown.

Move unique cases and assertions first, then retire duplicates and
proven-obsolete seams. Never drop an assertion from a kept test unless its mapped
keeper assertion already carries the same contract. Check pytest collection and
any explicit inventories/CI selectors for moved tests. Keep branch coverage and
other verification gates intact, and compare the post-cutover assertion inventory
with baseline: every removed assertion must be mapped to a keeper or the change
must be restored. If a requested LOC target is unmet, stop and report the
shortfall instead of pruning further. Record durable ownership lessons in
existing scoped guidance only when that documentation change is in scope; do not
invent line-cap baselines.

Done when every lane plan is applied, its keepers and support consumers pass,
collection accounts for every intended retained case, and the assertion inventory
comparison has no unmapped removal.

## 6. Preservation review

Have independent read-only reviewers compare the full base-to-head deletion and
assertion inventory against the keepers, divided by boundary group. Supply the
pinned baseline, full file inventory, assertion-mapping ledger, layer plans, full
diff, and final changes rather than a truncated diff summary. Reviewers look for
any removed or weakened assertion with no equivalent keeper proof, contracts
losing their only proof, fixtures supplying the promised outcome, unreachable
assertions, and hidden mock assumptions.

For every consolidated or deleted contract whose keeper does not carry an
unchanged superset of the assertions, deliberately mutate its production owner in
an isolated checkout and confirm the keeper fails for the intended reason. Restore
the exact prior bytes, verify restoration, and rerun the keeper. Apply the same
check to restored and uncertain transferred assertions; a collection/import error
is not a caught behavioral mutation.

Done when every removed or weakened assertion has a named keeper and mutation
proof (or the candidate was restored), every reported gap is restored or rejected
with source evidence, each checked contract catches its mutation, and no mutation
remains in the change.

## 7. Product defects

Reproduce retained baseline failures and classify environment, harness, or
product causes. Repair relevant product defects at their owner within authorized
scope, separating them from pruning (and into a separate commit if committing
is authorized). Exercise the owning boundary with a control that removes the fix
and shows the old failure, then the candidate with the same harness and inputs.

Keep unrelated discrepancies outside the campaign's edits; report them as
remaining work or blockers. A retained failure is never a reason to delete its
test, weaken its assertion, disable a hook, or relax coverage.

Done when each required repaired defect has failing control and passing candidate
proof; unresolved required defects keep the campaign in progress.

## 8. Reconcile and hand off

When the base advances, follow Daydream's linear-history policy: rebase onto the
current base on the authorized branch, preserving user edits. Coordinate any
published-history rewrite that is outside existing authorization. If upstream
changes a retired file, inspect every new contract and port it to the keeper
before resolving deletion;
retain the file if the keeper cannot yet preserve its proof.

Rerun the subsystem and shared consumers on the reconciled head, then the
[full Daydream gates](SKILL.md#validation).
Repeat required external proof where the reconciliation affects it. Hook-enabled
commit/push success is mandatory for any authorized landing.

Hand off the [skill report](SKILL.md#landing-and-handoff), plus baseline/final
test/support and separate production counts, collected-node and assertion
inventory deltas, lanes/retired layers/keepers and assertion mappings,
preservation gaps and mutation results, defect control/candidate evidence,
execution coverage separately, achievable LOC reduction versus any requested
target (including shortfall), and comparable runtime measurements if requested.
Record unavailable proof explicitly; completed scope and remaining scope must be
clear.

Adapted for Daydream from OpenClaw's
[campaign guide](https://github.com/openclaw/openclaw/blob/main/.agents/skills/test-audit/CAMPAIGN.md).
Upstream copyright and MIT terms are retained in [LICENSE](LICENSE).
