"""Standard-library reading of Daydream's local evidence documents.

A document is canonical typed JSONL: each line is one record object whose ``kind``
names its type and whose ``seq`` numbers it. This module verifies the sequence and
seal and reduces the records to the document view that Daydream's own reducer
(``daydream/evidence/journal.py``) produces. No Daydream imports.
"""

import hashlib
import json

SEAL = "seal"
# Mirrors daydream.evidence.models.GENERIC_MODEL_LABELS.
GENERIC_MODELS = frozenset({"antigravity", "claude", "codex", "osprey", "pi-native", "unknown", ""})
_CONTEXT_FIELDS = ("context_sha256", "system_prompt_sha256", "tools_sha256", "system_prompt", "tools")
_SURFACE_ORDER = {"system_prompt": 0, "tools": 1}
_ENVELOPE = ("kind", "seq", "time_unix_nano", "trace_id", "span_id")


def is_evidence_line(value):
    """Whether a decoded JSON line is a typed evidence record."""
    return isinstance(value, dict) and isinstance(value.get("kind"), str) and "seq" in value


def _fields(record):
    """A record's own fields, without the journal envelope or absent values."""
    return {key: value for key, value in record.items() if key not in _ENVELOPE and value is not None}


def records(raw):
    """Decode and verify lines; return (records, sealed, problem). Records before a problem are kept."""
    decoded, digest, start = [], hashlib.sha256(), 0
    try:
        while start < len(raw):
            end = raw.find(b"\n", start)
            if end < 0:
                raise ValueError("document ends with a truncated record")
            line = raw[start:end + 1]
            start = end + 1
            record = json.loads(line)
            if not is_evidence_line(record):
                raise ValueError("line is not an evidence record")
            if record["seq"] != len(decoded):
                raise ValueError("record sequence is broken")
            if decoded and decoded[-1][0] == SEAL:
                raise ValueError("document continues after its seal")
            body = _fields(record)
            if record["kind"] == SEAL and (body.get("record_count") != len(decoded)
                                           or body.get("sha256") != digest.hexdigest()):
                decoded.append((SEAL, body))
                return decoded, False, "seal does not match its records"
            decoded.append((record["kind"], body))
            digest.update(line)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return decoded, False, str(exc)
    sealed = bool(decoded) and decoded[-1][0] == SEAL
    return decoded, sealed, None if sealed else "document is not sealed"


def _upgrade(step, model):
    if step.get("source") == "agent" and (step.get("model_name") or "") in GENERIC_MODELS:
        return {**step, "model_name": model}
    return step


def _merge_context(contexts, body):
    """Deduplicate a request context by digest; redaction flags and surfaces from any copy stick."""
    context = contexts.setdefault(body["context_sha256"], {key: body[key] for key in _CONTEXT_FIELDS if key in body})
    incoming = body.get("extra")
    if not incoming:
        return
    merged = dict(context.get("extra") or {})
    merged.update({key: value for key, value in incoming.items()
                   if key not in ("redacted", "redacted_surfaces", "redaction_failed")})
    for flag in ("redacted", "redaction_failed"):
        if merged.get(flag) is True or incoming.get(flag) is True:
            merged[flag] = True
    if "redacted_surfaces" in merged or "redacted_surfaces" in incoming:
        seen = dict.fromkeys(item for source in (merged.get("redacted_surfaces"), incoming.get("redacted_surfaces"))
                             if isinstance(source, list) for item in source if isinstance(item, str))
        merged["redacted_surfaces"] = sorted(seen, key=lambda item: _SURFACE_ORDER.get(item, 2))
    context["extra"] = merged


def reduce(raw):
    """Reduce one document's bytes to the document view (``extra.partial`` when incomplete)."""
    decoded, sealed, problem = records(raw)
    if not decoded or decoded[0][0] != "open":
        raise ValueError("evidence document has no open record")
    opened = decoded[0][1]
    model = opened.get("agent_model_name") or ""
    steps, phase_events, summaries, profile, snapshot, finished = {}, [], [], None, None, set()
    contexts = {}
    for name, body in decoded[1:]:
        if name == "step":
            steps[body["step"]["step_id"]] = body["step"]
        elif name == "model":
            model = body["model_name"]
            steps = {key: _upgrade(step, model) for key, step in steps.items()}
        elif name == "phase_event":
            phase_events.append(body)
        elif name == "subtrajectory":
            summaries.append(body["summary"])
            if snapshot is not None and isinstance(body["summary"].get("invocation_id"), str):
                finished.add(body["summary"]["invocation_id"])
        elif name == "request_context":
            _merge_context(contexts, body)
        elif name == "profile":
            profile = body
        elif name == "snapshot":
            snapshot, finished = body, set()
    seal = decoded[-1][1] if sealed else None
    extra = dict(opened.get("extra") or {})
    complete = sealed and problem is None
    partial = seal is None or not complete or bool(seal.get("aborted")) or seal.get("capture_complete") is False
    active = []
    if seal is not None:
        extra["run_ended_at"] = seal["run_ended_at"]
        if seal.get("capture_complete") is False:
            extra["snapshot_at"] = seal["run_ended_at"]
        final_metrics = dict(seal["final_metrics"])
    elif snapshot is not None:
        extra["snapshot_at"] = snapshot["snapshot_at"]
        for invocation in snapshot.get("active_invocations", []):
            if invocation["summary"].get("invocation_id") in finished:
                continue
            for step in invocation["steps"]:
                steps.setdefault(step["step_id"], step)
            active.append(invocation["summary"])
        active.extend(snapshot.get("active_forks", []))
        final_metrics = {**snapshot["final_metrics"], "total_steps": len(steps)}
        if snapshot.get("active_dispatches"):
            extra["active_dispatches"] = snapshot["active_dispatches"]
    else:
        final_metrics = {"total_steps": len(steps)}
    if profile is not None:
        extra.update(profile)
    if phase_events:
        extra["phase_events"] = phase_events
    if summaries or active:
        extra["subtrajectories"] = [*summaries, *active]
    if contexts:
        extra["request_contexts"] = contexts
    if partial:
        extra["partial"] = True
    view = {"session_id": opened["session_id"], "trajectory_id": opened["trajectory_id"],
            "parent_trajectory_id": opened.get("parent_trajectory_id"), "run_flow": opened.get("run_flow"),
            "agent": {"name": "daydream", "version": opened["agent_version"], "model_name": model},
            "steps": [steps[key] for key in sorted(steps)], "final_metrics": final_metrics, "extra": extra}
    return view, problem


def embedded(document):
    """Verify one record document against its digest and identity; return (view, problem)."""
    if not isinstance(document, dict) or set(document) != {"trajectory_id", "session_id", "sha256", "evidence_jsonl"}:
        raise ValueError("evidence document fields are malformed")
    raw = document["evidence_jsonl"].encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != document["sha256"]:
        raise ValueError(f"evidence document {document['trajectory_id']!r} differs from its sha256")
    view, problem = reduce(raw)
    if view["trajectory_id"] != document["trajectory_id"] or view["session_id"] != document["session_id"]:
        raise ValueError("evidence document identity differs from its records")
    return view, problem


def with_views(record):
    """Copy a record, replacing each document's raw lines by its verified ``view``.

    Pointers into embedded evidence address this copy:
    ``/trajectories/value/documents/<i>/view/steps/<n>/...``. Raw ``evidence_jsonl`` text is
    dropped from the copy so searches see each value once; ``sha256`` stays.
    """
    section = record.get("trajectories")
    if not isinstance(section, dict) or section.get("status") != "available":
        return record
    value = section.get("value") or {}
    documents = []
    for document in value.get("documents", []):
        view, problem = embedded(document)
        documents.append({"trajectory_id": document["trajectory_id"], "session_id": document["session_id"],
                          "sha256": document["sha256"], "evidence_problem": problem, "view": view})
    return {**record, "trajectories": {**section, "value": {**value, "documents": documents}}}
