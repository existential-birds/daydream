"""The one home of review-domain System 1 rubrics, shared by live review gates and shadow calibration.

Every set carries the parallel prompt-injection guard. Rubric wording is calibrated: change it only with
a fresh shadow calibration (``daydream-research calibrate-system1``).
"""

from __future__ import annotations

from daydream.committed_review_prompts import REVIEW_CONFIDENCE_CRITERIA, REVIEW_RISK_CRITERIA, REVIEW_RISK_INSTRUCTION
from daydream.system1 import ChoiceQuestion, DecisionQuestion, NoulQuestion, ScoreQuestion, with_injection_guard

TARGET_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "non_behavioral": NoulQuestion(
        "Is this file diff strictly non-behavioral (comments, documentation, formatting, "
        "lockfiles, snapshots, or pure import/identifier reordering) with no plausible "
        "runtime, security, or contract defect?",
        "Only comments, markdown/docs, whitespace/formatting, lockfile/snapshot churn, "
        "or mechanical edits that cannot alter runtime logic, contracts, or security.",
        "Modifies executable code, control flow, data handling, types/schemas, configuration, "
        "queries, permissions, tests asserting behavior, or anything that could introduce a defect.",
    ),
    "cross_file_contract": NoulQuestion(
        "Does this diff modify an exported symbol signature, shared schema, public API, "
        "configuration key, or cross-file invariant?",
        "Changes a contract, signature, schema, or shared state consumed by other files.",
        "Changes remain purely internal to this file with no external contract change.",
    ),
    "risk_tier": ChoiceQuestion({
        "mechanical": "Formatting, comments, docs, snapshots, or trivial renames.",
        "low": "Small isolated helper, simple test update, or straightforward plumbing.",
        "medium": "Meaningful business logic, error handling, state updates, or API changes.",
        "high_critical": "Auth, security, concurrency, data integrity, persistence, or subtle invariants.",
    }, "Classify the defect-review risk tier of this changed file."),
    "defect_risk": ScoreQuestion([
        "No plausible defect risk (purely mechanical/docs)",
        "Very low risk (trivial isolated change)",
        "Moderate risk (standard behavioral change)",
        "Elevated risk (complex state, edge cases, or boundary changes)",
        "High risk (security, concurrency, data loss, or subtle cross-cutting invariants)",
    ], "Rate how likely this diff is to harbor a real correctness, security, or contract defect."),
})
HISTORICAL_CONTEXT_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "substantive_intent": NoulQuestion(
        "Does this PR title, body, or author description state non-obvious behavioral "
        "requirements, edge-case constraints, invariants, compatibility guarantees, or "
        "intentional design tradeoffs that matter when judging whether code changes are correct?",
        "Explains specific requirements, constraints, invariants, backwards-compatibility "
        "rules, or non-obvious tradeoffs that affect defect evaluation.",
        "Empty, boilerplate PR template/checklist, generic title/summary restating file names, "
        "or prose containing no correctness-relevant constraints.",
    ),
})
SUPPORTING_FILE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "relevant_to_diff": NoulQuestion(
        "Is inspecting this supporting repository file likely necessary to verify the "
        "correctness, invariants, or contracts of the changed diff?",
        "Directly defines, consumes, configures, or tests interfaces, types, state, "
        "or invariants modified by the diff.",
        "Unrelated or generic utility whose contents are unlikely to affect whether the diff has a bug.",
    ),
    "relevance_score": ScoreQuestion([
        "Not relevant to verifying the diff",
        "Tangentially related background only",
        "Useful context on conventions or sibling behavior",
        "Directly defines, calls, or tests modified interfaces or invariants",
    ], "Rate how useful reading this supporting file is for verifying the changed diff."),
})
REVIEW_CONFIDENCE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "merge_readiness": ScoreQuestion(
        REVIEW_CONFIDENCE_CRITERIA,
        "Rate how ready this reviewed change is to merge, given the review's confirmed findings.",
    ),
})
REVIEW_RISK_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "change_risk": ChoiceQuestion(REVIEW_RISK_CRITERIA, REVIEW_RISK_INSTRUCTION),
})

CLAIM_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "obviously_invalid": NoulQuestion(
        "Is this proposed code-review claim clearly invalid, purely stylistic/speculative, "
        "lacking a concrete trigger/consequence, or directly contradicted by the cited diff?",
        "Clearly contradicted by the cited code, purely stylistic preference, speculative "
        "without concrete failure mode, or trivial noise.",
        "Plausible correctness, security, data-integrity, or contract bug that warrants independent verification.",
    ),
    "needs_repo_search": NoulQuestion(
        "Does verifying or refuting this claim require reading callers, definitions, or files "
        "outside the cited diff hunk and enclosing function?",
        "Requires checking external callers, callees, config, or cross-file invariants.",
        "Self-contained within the cited hunk and enclosing symbol.",
    ),
    "severity": ChoiceQuestion({
        "high": "Security vulnerability, data loss/corruption, crash, or broken critical contract.",
        "medium": "Real functional defect, edge-case bug, or degraded reliability under realistic inputs.",
        "low": "Minor edge case, localized non-critical bug, or low-impact defect.",
    }, "Classify the calibrated severity of this claim under Daydream's consequence rubric."),
})
CLAIM_DUPLICATE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "is_duplicate": NoulQuestion(
        "Do these two proposed code-review claims describe the same underlying defect or "
        "root cause such that one challenge session should evaluate and deduplicate them together?",
        "Both claims target the same bug, failure mode, or overlapping root cause.",
        "The two claims describe independent defects with distinct failure modes.",
    ),
})
CROSS_ASSIGNMENT_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "cross_boundary_needed": NoulQuestion(
        "Could interactions across these separately reviewed file groups introduce a defect "
        "(broken interface, mismatched schema/config, shared state bug, or caller/callee drift) "
        "that would be invisible when reviewing each group in isolation?",
        "Multiple groups touch coupled interfaces, shared state, schemas, or contracts.",
        "Groups are independent mechanical, doc, or isolated module changes.",
    ),
})
BATCH_PAIR_COUPLING_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "coupled_boundary": NoulQuestion(
        "Do the changes in Batch A and Batch B share an interface, invariant, schema, "
        "configuration contract, or shared state boundary that should be cross-checked together?",
        "Batch A and Batch B modify interacting APIs, types, callers/callees, or shared state.",
        "Batch A and Batch B are independent changes with no meaningful cross-batch interaction.",
    ),
})

