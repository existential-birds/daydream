---
name: abstraction-hunt
description: "Find the single abstraction whose elimination would most improve Daydream's simplicity, readability, maintainability or performance. Fans out read-only scouts across the repository, verifies the winner against the code, and drafts or files the refactor issue. Use when choosing the next codebase-improvement item."
---

# Abstraction hunt

Choose **one** abstraction to eliminate next: a class, protocol, registry, decorator,
wrapper layer, parameter-threading convention, data carrier or indirection module.
Pick the one whose removal gives the largest gain in simplicity, readability,
maintainability or performance. The result is one verified candidate with a refactor
issue, not a list of tasks.

This skill is read-only until the user asks for an issue. Related skills own the
other steps:
- [implementation-audit](../implementation-audit/SKILL.md) reviews the design of a
  given scope.
- [daydream-deadcode-sweep](../daydream-deadcode-sweep/SKILL.md) applies removals.
- [prepare-implement](../prepare-implement/SKILL.md) turns the filed issue into a
  delivery prompt.

The final step hands off to prepare-implement; do not write the delivery prompt here.

## What counts as a win

Rank candidates on these criteria, in this order:
1. **Concepts removed.** The reader no longer has to learn a mechanism. Two ways of
   doing one thing becoming one way is the strongest signal.
2. **Breadth.** The number of signatures, call sites and files that get simpler.
   Pass-through plumbing across many layers beats a local helper.
3. **Net lines removed** in `daydream/` and `tests/`, counting the replacement code.
4. **Runtime cost removed**, such as repeated resolution, extra subprocesses or
   copies.
5. **Risk and churn.** Breaking a public contract is acceptable when the
   [extension API policy](../../../docs/extensions.md) and
   [SemVer policy](../../../CONTRIBUTING.md#versioning-and-changelog) allow it.

Deliberate contracts are not candidates. The architecture and invariants in
[AGENTS.md](../../../AGENTS.md) are the authority on which boundaries exist on
purpose, so read it rather than relying on memory. A protocol counts as a real seam
when it has several production implementations or a test fake. Report contracts
you reject so that the next run does not re-investigate them.

## Procedure

### 1. Establish a baseline
- Read AGENTS.md, CONTRIBUTING.md and the docs it links for the areas you will
  rank. Record `git rev-parse HEAD` and the worktree status.
- Exclude work that is already decided. List open and recently closed refactor
  issues with
  `gh api "repos/{owner}/{repo}/issues?labels=refactor&state=all&per_page=50"`,
  and recent refactors with `git log --oneline --grep='^refactor' -50`. Pass
  these to the scouts as already handled.
- Keep scratch files outside the repository, for example in the agent's
  scratchpad or under `git rev-parse --git-path abstraction-hunt`.

### 2. Plan the slices
- Measure the package:
  `find daydream -name '*.py' -not -path '*/__pycache__/*' | xargs wc -l | sort -n`,
  plus line counts per directory.
- Cut about eight disjoint subsystem slices along the AGENTS.md owner table, for
  example: flows, extensions and runner; backends and agent; the committed-review
  program; artifacts and workspace; Git and GitHub publication; evidence and data;
  phases, deep and improve; CLI, UI, config and utilities. Re-cut the slices when
  the owner table changes. Split any slice over about 12k lines.
- Add one **mechanical sweep** scout over the whole repository, using the brief
  below.

### 3. Fan out
Launch every scout in parallel as a read-only subagent, using your own model unless
the user chose another. Give each scout:
- the goal: one abstraction whose removal has the largest impact;
- its slice of paths, and permission to read any caller outside the slice;
- the instruction to read AGENTS.md first and the contract docs its slice names;
- the list of already-handled refactors;
- the patterns to look for: layers that only forward calls, protocols with one
  production implementation and no test fake, registries with one entry, a
  parameter that every caller passes through unchanged, a value carried both
  explicitly and ambiently, near-identical data carriers converted back and forth,
  a validation guard that exists only because callers pass the same thing twice,
  and modules that only re-export;
- the evidence to collect: definitions and production callers counted separately
  from test callers, lines that would disappear, whether tests fake or monkeypatch
  the abstraction, and whether any doc names it;
- the report format: at most 500 words, the top two candidates ranked, each with
  file:line, what it does, the evidence, its replacement, net lines in source and
  tests, and the contracts it touches, followed by the candidates it rejected and
  why.

**Mechanical sweep brief.** Use AST or grep scripts written outside the repository.
For every `Protocol` and ABC, count the concrete implementers and the use sites.
Find functions whose body is a single forwarding `return f(...)`. Find dataclasses,
TypedDicts and models that share most field names and have `to_*`/`from_*`
converters between them. Find injected callables (`clock=`, `runner=`,
`*_factory=`, `sleep=`) where production code always passes the default. Find the
modules most imported relative to their size. Find duplicated helpers. Read the
code behind every hit before ranking it.

### 4. Reconcile and shortlist
Put every scout's candidates into one table:
- name, location, the criteria above, and the scout's estimate;
- a status: verified, unverified or rejected.

Merge candidates that are the same thing found from different slices. Agreement
between scouts is evidence, but a mechanical hit that one scout read in full
outweighs a guess from another. Shortlist the top two or three.

### 5. Verify the shortlist yourself
Treat scout reports as leads. For each shortlisted candidate, read the definition
and every production caller, and recount with attribute-aware searches. Include
`module.name` access and string monkeypatch targets. Then choose the winner and
answer every question in the doubts checklist for it, recording the evidence:

- **Divergence:** does any caller pass a value that differs from the implicit or
  default one? Construct the list of creation sites.
- **Entry points:** which production entry points reach the abstraction? Is any of
  them reached without the surrounding setup that makes it redundant, such as
  standalone, hosted or script entry points?
- **Nesting:** does any entry point run inside another one and replace its state?
- **Concurrency:** do threads, task groups and long-lived reader tasks still see
  the same value? Check this against the pinned dependency, with a quick
  experiment where possible.
- **Public surface:** does it appear in the extension API or docs, persisted or
  sealed schemas, CLI flags or fork-facing modules? Does removing it need an
  extension API or schema version bump?
- **Tests:** which tests construct it, assign it or monkeypatch it? Which of them
  become simpler, and which need a different setup?
- **Origin:** check `git log -S` on the definition. Did a decision or issue
  introduce it on purpose?
- **Behavior change:** what observable behavior changes, for whom, and why that is
  acceptable?

If verification removes the winner, promote the next candidate and verify it the
same way.

### 6. Report
Give the user:
- the winning candidate, with the evidence and the answered doubts;
- the runners-up, as a short table with location and estimated lines;
- the deliberate contracts you rejected.

State what you read and what you only estimated. Ask the user only about decisions
that belong to them, such as accepting a breaking change.

### 7. File the issue (when asked)
Follow the layout of existing `refactor` issues. Title it
`refactor(<scope>)[!]: <decision>`, using `!` when a public contract breaks. Use
these sections:

1. **Problem** — the evidence and counts.
2. **Decision** — what goes, and why.
3. **Doubts checked before filing** — a table answering the checklist above.
4. **Proposed change** — per file and symbol, with approximate line numbers, the
   entry points, the tests, the docs and the changelog.
5. **Behavior that changes**
6. **Out of scope** — name the runners-up you deliberately left out.
7. **Acceptance criteria** — checkable items, including a `grep` that must return
   nothing and `make check`.
8. **Estimated size**

Label it `refactor` and the matching `area:*` labels, plus `breaking-change` when it
applies. End the body with the repository's generated-by footer. Write the body to a
file outside the repository, then create the issue through the REST API:

    gh api repos/{owner}/{repo}/issues -f title='refactor(<scope>)!: <decision>' \
      -F body=@<body-file> -f 'labels[]=refactor' -f 'labels[]=area:<area>' \
      -f 'labels[]=breaking-change' --jq .html_url

Drop the `breaking-change` label, and the `!` from the title, when no public contract
breaks. Then offer [prepare-implement](../prepare-implement/SKILL.md) for delivery.
