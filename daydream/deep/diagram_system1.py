"""System 1 semantic pre-gate for ``--diagram auto`` eligibility (#1974).

Asks whether each structurally eligible diagram kind would clarify the change and skips a kind
whose probability is below ``DAYDREAM_SYSTEM1_DIAGRAM_THRESHOLD``. Forced modes bypass the gate;
errors, refusals, and injection flags fail open to the structural decision.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from daydream.deep.diagram_trigger import Eligibility, KindDecision
from daydream.evidence.models import DaydreamPhase
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.system1 import DecisionQuestion, NoulQuestion, System1Client, usable, with_injection_guard

if TYPE_CHECKING:
    from collections.abc import Mapping

DIAGRAM_SEQUENCE_QUESTION = NoulQuestion(
    "Does this change introduce or materially modify a multi-component interaction flow "
    "that a sequence diagram would clarify for a reviewer?",
    "Introduces or meaningfully alters cross-component calls, async handoffs, protocol flows, "
    "or request/response orchestration across modules/services.",
    "Mechanical refactor, bulk rename, repetitive boilerplate, or flat changes where a "
    "sequence diagram adds no clarifying insight.",
)
DIAGRAM_FLOWCHART_QUESTION = NoulQuestion(
    "Does this change introduce or materially modify non-trivial branching or state-machine "
    "logic that a flowchart would clarify for a reviewer?",
    "Introduces or alters meaningful decision trees, fallback paths, retry/error states, "
    "or non-trivial control flow in a changed function.",
    "Simple input validation guards, mechanical table/switch additions, or routine boilerplate "
    "that needs no flowchart.",
)
DIAGRAM_DIFF_EXCERPT_MAX_BYTES = 12_288
# (eligibility attribute, question key, question, skip detail) per diagram kind.
_GATES: tuple[tuple[str, str, DecisionQuestion, str], ...] = (
    ("sequence", "sequence_clarifies", DIAGRAM_SEQUENCE_QUESTION, "no clarifying cross-component flow"),
    ("flowchart", "flowchart_clarifies", DIAGRAM_FLOWCHART_QUESTION, "no clarifying branching logic"),
)


def _gate_state(eligibility: Eligibility, diff_text: str, import_graph: Mapping[str, set[str]]) -> dict[str, object]:
    return {
        "code_files": list(eligibility.code_files[:40]),
        "modules": dict(list(eligibility.modules.items())[:40]),
        "services": dict(list(eligibility.services.items())[:40]),
        "cross_module_edges": eligibility.cross_module_edges,
        "import_edges": [[src, dst] for src, dsts in sorted(import_graph.items()) for dst in sorted(dsts)][:40],
        "candidate_roots": [
            {"file": root.file, "name": root.name, "line": root.line, "branch_points": root.branch_points}
            for root in eligibility.candidate_roots[:10]
        ],
        "diff_excerpt": truncate_utf8_to_budget(diff_text, DIAGRAM_DIFF_EXCERPT_MAX_BYTES),
    }


async def apply_system1_diagram_gate(
    eligibility: Eligibility,
    *,
    client: System1Client,
    diff_text: str,
    import_graph: Mapping[str, set[str]],
    session_id: str | None = None,
) -> Eligibility:
    """Apply System 1 semantic pre-checks to ``--diagram auto`` eligibility; fail open on errors."""
    ready = client.with_remaining_budget()
    gates = [gate for gate in _GATES if getattr(eligibility, gate[0]).eligible]
    if eligibility.force != "auto" or ready is None or not gates:
        return eligibility
    outcome = await ready.evaluate(
        _gate_state(eligibility, diff_text, import_graph),
        with_injection_guard({key: question for _attr, key, question, _detail in gates}),
        phase=DaydreamPhase.DIAGRAM,
        session_id=session_id,
    )
    decided = usable(outcome)
    if decided is None:
        return eligibility
    threshold = ready.config.gates.diagram_min_probability
    skipped = {
        attr: KindDecision(
            eligible=False,
            rule="system1-gate",
            reason=f"System 1 semantic gate skipped {attr} diagram (p={p:.3f} < {threshold:.2f}; {detail}).",
        )
        for attr, key, _question, detail in gates
        if (p := decided.noul(key)) is not None and p < threshold
    }
    return replace(
        eligibility,
        sequence=skipped.get("sequence", eligibility.sequence),
        flowchart=skipped.get("flowchart", eligibility.flowchart),
    ) if skipped else eligibility
