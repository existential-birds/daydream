"""Cross-assignment ROI and slow reasoning-turn measurements over Daydream traces (#2081).

Pure standard library; no Daydream imports, no command execution, and no artifact writes.
Missing telemetry stays ``None`` (never fabricated as ``0``), and invocations without
native generation timing are counted explicitly under ``timing_unavailable_invocations``.
"""

import datetime
import json
import math

_ASSIGNMENT_MARKER = " Committed review assignment: "
_SUBMISSION_TOOLS = frozenset({"structured_output", "review_admit"})
_REASONING_PART_TYPES = frozenset({"reasoning", "thinking"})
_TOOL_PART_TYPES = frozenset({"tool_call", "toolCall"})
_INTERPRETATION_SUFFIX = (
    "missing telemetry stays null and invocations without generation_lifecycle timing are counted "
    "under timing_unavailable_invocations."
)


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _int(value):
    return value if type(value) is int and value >= 0 else None


def _r6(value):
    return round(value, 6) if value is not None else None


def _sum_optional(values):
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _sum_complete(rows, key):
    present = [row[key] for row in rows if row[key] is not None]
    return sum(present) if len(present) == len(rows) else None


def _ts(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt


def _duration_s(start, end):
    t_start, t_end = _ts(start), _ts(end)
    if t_start is None or t_end is None:
        return None
    delta = (t_end - t_start).total_seconds()
    return round(delta, 6) if delta >= 0 else None


def _failed(result):
    extra = result.get("extra") or {}
    return (
        extra.get("is_error") is True
        or extra.get("exit_code") not in (None, 0)
        or extra.get("status") in ("failed", "error", "cancelled", "interrupted")
    )


def _assignment_from_step(step):
    message = step.get("message")
    if not isinstance(message, str) or _ASSIGNMENT_MARKER not in message:
        return None
    _, _, tail = message.partition(_ASSIGNMENT_MARKER)
    try:
        parsed, _ = json.JSONDecoder().raw_decode(tail)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _stage_of_event(event):
    meta = event.get("metadata")
    if isinstance(meta, dict) and isinstance(meta.get("stage"), str):
        return meta["stage"]
    return event.get("stage") if isinstance(event.get("stage"), str) else None


def _authoritative_total(inv):
    gl = inv.get("generation_lifecycle")
    return gl.get("authoritative_total") if isinstance(gl, dict) else None


def _invocation_phase(inv, steps_by_id):
    inv_phase = inv.get("phase")
    if inv_phase is not None:
        return inv_phase
    return next(
        (phase for sid in inv.get("step_ids") or ()
         if (st := steps_by_id.get(sid)) is not None
         and (phase := (st.get("extra") or {}).get("daydream_phase")) is not None),
        None,
    )


def _phase_intervals(doc):
    def row(start, end=None):
        anchor = end if end is not None else start
        ended_at = end.get("timestamp") if end is not None else None
        return {
            "scope_id": anchor.get("scope_id"),
            "phase": anchor.get("phase"),
            "stage": _stage_of_event(start) or (_stage_of_event(end) if end is not None else None),
            "started_at": start.get("timestamp"),
            "ended_at": ended_at,
            "duration_s": _duration_s(start.get("timestamp"), ended_at) if end is not None else None,
        }

    starts = {}
    rows = []
    for event in (doc.get("extra") or {}).get("phase_events") or []:
        if not isinstance(event, dict):
            continue
        key = (event.get("session_id"), event.get("scope_id"), event.get("phase"))
        kind = event.get("event")
        if kind == "phase_start":
            starts[key] = event
        elif kind == "phase_end":
            rows.append(row(starts.pop(key, {}), event))
    rows.extend(row(start) for start in starts.values())
    return rows


def _match_interval(intervals, inv, inv_phase):
    """Match an Invocation summary to its narrowest enclosing/overlapping phase interval."""
    inv_scope = inv.get("scope_id")
    if inv_scope is not None:
        by_scope = next((iv for iv in intervals if iv.get("scope_id") == inv_scope), None)
        if by_scope is not None:
            return by_scope
    candidates = [
        iv for iv in intervals
        if inv_phase is None or iv.get("phase") is None or iv.get("phase") == inv_phase
    ]
    inv_start, inv_end = _ts(inv.get("started_at")), _ts(inv.get("ended_at"))
    if inv_start is not None:
        matched = []
        for iv in candidates:
            iv_start, iv_end = _ts(iv.get("started_at")), _ts(iv.get("ended_at"))
            if iv_start is None:
                continue
            if iv_start <= inv_start and (iv_end is None or inv_start <= iv_end):
                rank = 0 if (iv_end is not None and inv_end is not None and inv_end <= iv_end) else 1
            elif (iv_end is None or inv_start <= iv_end) and (inv_end is None or iv_start <= inv_end):
                rank = 2
            else:
                continue
            dur = iv["duration_s"]
            matched.append(((rank, dur is None, dur if dur is not None else float("inf"), iv.get("stage") is None), iv))
        if matched:
            return min(matched, key=lambda pair: pair[0])[1]
    return candidates[0] if len(candidates) == 1 else None


def _delivered_finding_ids(record):
    section = record.get("findings")
    if not isinstance(section, dict) or section.get("status") != "available":
        return None
    value = section.get("value")
    items = value.get("items") if isinstance(value, dict) else None
    if not isinstance(items, list):
        return None
    ids = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in ("uid", "item_uid"):
            val = item.get(key)
            if isinstance(val, str) and val:
                ids.add(val)
                if key == "item_uid" and ":item:" in val:
                    ids.add(val.replace(":item:", ":claim:", 1))
        for src in item.get("source_uids") or ():
            if isinstance(src, str) and src:
                ids.add(src)
    return ids


def _receipt_claim_uids(results):
    uids = []
    for result in results:
        content = result.get("content")
        parsed = None
        if isinstance(content, dict):
            parsed = content
        elif isinstance(content, str):
            try:
                parsed = json.loads(content)
            except ValueError:
                parsed = None
        if not isinstance(parsed, dict):
            continue
        admitted = parsed.get("admitted")
        claims = admitted.get("claims") if isinstance(admitted, dict) else None
        if isinstance(claims, list):
            for entry in claims:
                if isinstance(entry, dict) and isinstance(entry.get("uid"), str) and entry["uid"]:
                    uids.append(entry["uid"])
    return uids


def _metrics_from_steps(doc_steps):
    costs, prompts, completions, reasonings = [], [], [], []
    for step in doc_steps:
        metrics = step.get("metrics")
        if not isinstance(metrics, dict):
            continue
        costs.append(_num(metrics.get("cost_usd")))
        prompts.append(_int(metrics.get("prompt_tokens")))
        completions.append(_int(metrics.get("completion_tokens")))
        extra = metrics.get("extra") if isinstance(metrics.get("extra"), dict) else {}
        reasonings.append(_int(extra.get("reasoning_tokens")))
    return {
        "cost_usd": _sum_optional(costs),
        "prompt_tokens": _sum_optional(prompts),
        "completion_tokens": _sum_optional(completions),
        "reasoning_tokens": _sum_optional(reasonings),
    }


def _metrics_from_mapping(mapping):
    if not isinstance(mapping, dict):
        return {}
    extra = mapping.get("extra") if isinstance(mapping.get("extra"), dict) else {}
    return {
        "cost_usd": _num(mapping.get("total_cost_usd", mapping.get("cost_usd"))),
        "prompt_tokens": _int(mapping.get("total_prompt_tokens", mapping.get("input_tokens"))),
        "completion_tokens": _int(mapping.get("total_completion_tokens", mapping.get("output_tokens"))),
        "reasoning_tokens": _int(
            mapping.get("reasoning_tokens", extra.get("reasoning_tokens", extra.get("total_reasoning_tokens")))
        ),
    }


def _merge_metrics(*sources):
    merged = {"cost_usd": None, "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None}
    for source in sources:
        for key in merged:
            if merged[key] is None and source.get(key) is not None:
                merged[key] = source[key]
    merged["cost_usd"] = _r6(merged["cost_usd"])
    return merged


def _extract_claims_and_calls(doc_steps):
    agent_steps = 0
    tool_calls = 0
    claims_proposed = 0
    claim_uids = []
    for step in doc_steps:
        if step.get("source") == "agent":
            agent_steps += 1
        results = (step.get("observation") or {}).get("results") or []
        for call in step.get("tool_calls") or []:
            tool_calls += 1
            name = call.get("function_name")
            if not isinstance(name, str) or name.removeprefix("mcp__daydream__") not in _SUBMISSION_TOOLS:
                continue
            call_id = call.get("tool_call_id")
            matched = [r for r in results if call_id is not None and r.get("source_call_id") == call_id]
            if any(_failed(r) for r in matched):
                continue
            uids = _receipt_claim_uids(matched)
            claim_uids.extend(uids)
            arguments = call.get("arguments")
            arg_claims = arguments.get("claims") if isinstance(arguments, dict) else None
            if isinstance(arg_claims, list):
                claims_proposed += len(arg_claims)
            elif uids:
                claims_proposed += len(uids)
    return agent_steps, tool_calls, claims_proposed, list(dict.fromkeys(claim_uids))


def _doc_pointer(trace, index):
    return f"{trace['prefix']}/{index}/view" if trace["prefix"] is not None else ""


def _cross_assignment_entries(trace, *, doc_filter=None, phase_filter=None):
    docs = trace["docs"]
    root = next((d for d in docs if d.get("trajectory_id") == trace["root_id"]), None)
    root_cost = _num((root.get("final_metrics") or {}).get("total_cost_usd")) if root else None
    delivered_ids = _delivered_finding_ids(trace["record"])
    entries = []

    for di, doc in enumerate(docs):
        if doc_filter is not None and doc_filter != di:
            continue
        intervals = _phase_intervals(doc)
        cross_intervals = [iv for iv in intervals if iv.get("stage") == "committed-cross-assignment"]
        doc_steps = doc.get("steps") or []
        assignments = [
            (step, parsed) for step in doc_steps
            if (parsed := _assignment_from_step(step)) is not None and parsed.get("kind") == "cross_assignment"
        ]
        if not cross_intervals and not assignments:
            continue
        dp = _doc_pointer(trace, di)
        invocations = [
            (ii, inv) for ii, inv in enumerate((doc.get("extra") or {}).get("subtrajectories") or [])
            if isinstance(inv, dict) and inv.get("invocation_id")
        ]
        is_dedicated_fork = (
            bool(doc.get("parent_trajectory_id"))
            or (trace["root_id"] is not None and doc.get("trajectory_id") != trace["root_id"])
        )

        if is_dedicated_fork:
            only_inv = invocations[0][1] if len(invocations) == 1 else None
            entry_phase = (
                cross_intervals[0].get("phase") if cross_intervals
                else (only_inv.get("phase") if only_inv else next(
                    ((st.get("extra") or {}).get("daydream_phase") for st in doc_steps
                     if (st.get("extra") or {}).get("daydream_phase") is not None),
                    None,
                ))
            )
            if phase_filter and entry_phase != phase_filter:
                continue
            work_id = (
                assignments[0][1].get("work", {}).get("work_id")
                if assignments and isinstance(assignments[0][1].get("work"), dict)
                else (cross_intervals[0]["scope_id"] if cross_intervals else None)
            )
            dur = (
                cross_intervals[0]["duration_s"]
                if cross_intervals and cross_intervals[0]["duration_s"] is not None
                else (_duration_s(only_inv.get("started_at"), only_inv.get("ended_at")) if only_inv else None)
            )
            metrics = _merge_metrics(
                _metrics_from_mapping(doc.get("final_metrics")),
                _metrics_from_mapping(_authoritative_total(only_inv) if only_inv else None),
                _metrics_from_steps(doc_steps),
            )
            entries.append(_build_cross_entry(
                di=di, doc=doc, pointer=dp, work_id=work_id, duration_s=dur, scoped_steps=doc_steps,
                metrics=metrics, root_cost=root_cost, delivered_ids=delivered_ids,
            ))
            continue

        steps_by_id = {step.get("step_id"): step for step in doc_steps if step.get("step_id") is not None}
        cross_step_ids = {step.get("step_id") for step, _ in assignments}
        for ii, inv in invocations:
            inv_phase = _invocation_phase(inv, steps_by_id)
            if phase_filter and inv_phase != phase_filter:
                continue
            inv_step_ids = set(inv.get("step_ids") or ())
            matched_iv = _match_interval(intervals, inv, inv_phase)
            matched_cross_iv = matched_iv if (matched_iv and matched_iv.get("stage") == "committed-cross-assignment") else None
            if not (
                _stage_of_event(inv) == "committed-cross-assignment"
                or matched_cross_iv is not None
                or (inv_step_ids & cross_step_ids)
            ):
                continue
            cross_iv = matched_cross_iv or _match_interval(cross_intervals, inv, inv_phase)
            scoped = [steps_by_id[sid] for sid in inv.get("step_ids") or () if sid in steps_by_id]
            dur = (
                cross_iv["duration_s"] if cross_iv and cross_iv["duration_s"] is not None
                else _duration_s(inv.get("started_at"), inv.get("ended_at"))
            )
            metrics = _merge_metrics(
                _metrics_from_mapping(inv.get("usage")),
                _metrics_from_mapping(_authoritative_total(inv)),
                _metrics_from_steps(scoped),
            )
            work_id = next(
                (parsed["work"].get("work_id") for st, parsed in assignments
                 if st.get("step_id") in inv_step_ids and isinstance(parsed.get("work"), dict)),
                None,
            ) or inv.get("scope_id") or (cross_iv.get("scope_id") if cross_iv else None)
            entries.append(_build_cross_entry(
                di=di, doc=doc, pointer=f"{dp}/extra/subtrajectories/{ii}", work_id=work_id,
                duration_s=dur, scoped_steps=scoped, metrics=metrics, root_cost=root_cost,
                delivered_ids=delivered_ids,
            ))

    return entries


def _build_cross_entry(*, di, doc, pointer, work_id, duration_s, scoped_steps, metrics, root_cost, delivered_ids):
    agent_steps, tool_calls, claims_proposed, claim_uids = _extract_claims_and_calls(scoped_steps)
    if claims_proposed == 0:
        delivered = 0
    elif delivered_ids is not None and claim_uids:
        delivered = sum(uid in delivered_ids for uid in claim_uids)
    else:
        delivered = None
    cost = metrics["cost_usd"]
    cost_share = _r6(cost / root_cost if cost is not None and root_cost is not None and root_cost > 0 else None)
    return {
        "doc": di,
        "trajectory_id": doc.get("trajectory_id"),
        "pointer": pointer,
        "work_id": work_id,
        "agent_steps": agent_steps,
        "tool_calls": tool_calls,
        "duration_s": duration_s,
        "cost_usd": cost,
        "cost_share": cost_share,
        "prompt_tokens": metrics["prompt_tokens"],
        "completion_tokens": metrics["completion_tokens"],
        "reasoning_tokens": metrics["reasoning_tokens"],
        "claims_proposed": claims_proposed,
        "claim_uids": claim_uids,
        "delivered_findings": delivered,
        "zero_claim": claims_proposed == 0,
    }


def _slow_summary(items, *, threshold_s, total_timed, timing_unavailable, max_duration_s, extra=None):
    return {
        "threshold_s": threshold_s,
        **(extra or {}),
        "total_timed_generations": total_timed,
        "timing_unavailable_invocations": timing_unavailable,
        "slow_turn_count": len(items),
        "slow_reasoning_turn_count": sum(row["has_reasoning"] for row in items),
        "slow_turn_total_s": round(sum(row["duration_s"] for row in items), 3),
        "slow_turn_cost_usd": _r6(_sum_optional(row["cost_usd"] for row in items)),
        "max_duration_s": max_duration_s,
    }


def _steps_by_generation_id(doc_steps):
    mapping = {}
    for step in doc_steps:
        if not isinstance(step, dict):
            continue
        extra = step.get("extra")
        gen = extra.get("generation") if isinstance(extra, dict) else None
        gen_id = gen.get("generation_id") if isinstance(gen, dict) else None
        if isinstance(gen_id, str) and gen_id:
            mapping[gen_id] = step
    return mapping


def _draft_output_counts(draft, steps_by_gen_id):
    parts = draft.get("choice_parts")
    if isinstance(parts, list) and parts:
        reasoning_chars = 0
        tool_calls = 0
        for part in parts:
            if not isinstance(part, dict):
                continue
            part_kind = part.get("kind") or part.get("type")
            if part_kind in _REASONING_PART_TYPES:
                text = part.get("text") or part.get("thinking")
                if isinstance(text, str):
                    reasoning_chars += len(text)
            elif part_kind in _TOOL_PART_TYPES:
                tool_calls += 1
        return reasoning_chars, tool_calls
    gen_id = draft.get("generation_id")
    matched = steps_by_gen_id.get(gen_id) if isinstance(gen_id, str) and gen_id else None
    if matched is None:
        return None, None
    reasoning = matched.get("reasoning_content")
    reasoning_chars = len(reasoning) if isinstance(reasoning, str) else 0
    calls = matched.get("tool_calls")
    tool_calls = len(calls) if isinstance(calls, list) else 0
    return reasoning_chars, tool_calls


def _slow_reasoning_turns(trace, *, doc_filter=None, phase_filter=None, threshold_s=30.0):
    items = []
    total_timed = 0
    timing_unavailable = 0
    max_duration_s = None

    for di, doc in enumerate(trace["docs"]):
        if doc_filter is not None and doc_filter != di:
            continue
        dp = _doc_pointer(trace, di)
        intervals = _phase_intervals(doc)
        steps_by_id = {step.get("step_id"): step for step in (doc.get("steps") or []) if step.get("step_id") is not None}

        for ii, inv in enumerate((doc.get("extra") or {}).get("subtrajectories") or []):
            if not isinstance(inv, dict) or not inv.get("invocation_id"):
                continue
            inv_phase = _invocation_phase(inv, steps_by_id)
            if phase_filter and inv_phase != phase_filter:
                continue
            gl = inv.get("generation_lifecycle")
            drafts = gl.get("drafts") if isinstance(gl, dict) else None
            if not isinstance(drafts, list):
                timing_unavailable += 1
                continue
            inv_timed = 0
            matched_iv = _match_interval(intervals, inv, inv_phase)
            stage = _stage_of_event(inv) or (matched_iv.get("stage") if matched_iv is not None else None)
            inv_steps = (
                [steps_by_id[sid] for sid in inv["step_ids"] if sid in steps_by_id]
                if isinstance(inv.get("step_ids"), list)
                else (doc.get("steps") or [])
            )
            steps_by_gen_id = _steps_by_generation_id(inv_steps)
            for gi, draft in enumerate(drafts):
                if not isinstance(draft, dict):
                    continue
                duration_ns = _int(draft.get("duration_ns"))
                if duration_ns is None:
                    continue
                inv_timed += 1
                total_timed += 1
                duration_s = round(duration_ns / 1_000_000_000, 3)
                max_duration_s = duration_s if max_duration_s is None else max(max_duration_s, duration_s)
                if duration_s < threshold_s:
                    continue
                usage = draft.get("usage") if isinstance(draft.get("usage"), dict) else {}
                reasoning_tokens = _int(usage.get("reasoning_tokens"))
                reasoning_chars, tool_calls = _draft_output_counts(draft, steps_by_gen_id)
                items.append({
                    "run_id": trace["run_id"],
                    "doc": di,
                    "trajectory_id": doc.get("trajectory_id"),
                    "invocation_id": inv.get("invocation_id"),
                    "phase": inv_phase,
                    "stage": stage,
                    "generation_id": draft.get("generation_id"),
                    "pointer": f"{dp}/extra/subtrajectories/{ii}/generation_lifecycle/drafts/{gi}",
                    "duration_s": duration_s,
                    "model_name": draft.get("model_name"),
                    "finish_reason": draft.get("finish_reason"),
                    "reasoning_tokens": reasoning_tokens,
                    "output_tokens": _int(usage.get("output_tokens")),
                    "reasoning_chars": reasoning_chars,
                    "has_reasoning": (
                        (reasoning_tokens is not None and reasoning_tokens > 0)
                        or (reasoning_chars is not None and reasoning_chars > 0)
                    ),
                    "tool_calls": tool_calls,
                    "cost_usd": _r6(_num(usage.get("cost_usd"))),
                })
            if inv_timed == 0:
                timing_unavailable += 1

    items.sort(key=lambda row: (-row["duration_s"], row["doc"], row["pointer"]))
    return {
        **_slow_summary(
            items, threshold_s=threshold_s, total_timed=total_timed,
            timing_unavailable=timing_unavailable, max_duration_s=max_duration_s,
        ),
        "items": items,
    }


def _page(items, *, offset, limit):
    return {
        "total": len(items),
        "offset": offset,
        "items": items[offset:offset + limit],
        "remaining": max(0, len(items) - offset - limit),
    }


def measure_trace(trace, *, doc=None, phase=None, slow_turn_s=30.0, offset=0, limit=12):
    """Measure cross-assignment ROI and slow reasoning turns for one loaded trace."""
    cross = _cross_assignment_entries(trace, doc_filter=doc, phase_filter=phase)
    slow = _slow_reasoning_turns(trace, doc_filter=doc, phase_filter=phase, threshold_s=slow_turn_s)
    slow_items = slow.pop("items")
    return {
        "source": trace["source"],
        "line": trace["line"],
        "run_id": trace["run_id"],
        "cross_assignment_roi": {
            "count": len(cross),
            "zero_claim_count": sum(row["zero_claim"] for row in cross),
            "total_claims_proposed": sum(row["claims_proposed"] for row in cross),
            "total_delivered_findings": _sum_complete(cross, "delivered_findings"),
            "total_cost_usd": _r6(_sum_optional(row["cost_usd"] for row in cross)),
            **_page(cross, offset=offset, limit=limit),
        },
        "slow_reasoning_turns": {**slow, **_page(slow_items, offset=offset, limit=limit)},
        "interpretation": (
            "Measured strictly from recorded generation_lifecycle durations and cross-assignment evidence; "
            + _INTERPRETATION_SUFFIX
        ),
    }


def measure_traces(traces, *, phase=None, slow_turn_s=30.0, offset=0, limit=12, scope_label="directory"):
    """Aggregate cross-assignment ROI and slow reasoning turns across multiple loaded traces."""
    run_rows = []
    all_cross = []
    all_slow = []
    total_timed = 0

    for trace in traces:
        cross = _cross_assignment_entries(trace, phase_filter=phase)
        slow = _slow_reasoning_turns(trace, phase_filter=phase, threshold_s=slow_turn_s)
        all_cross.extend({**row, "run_id": trace["run_id"]} for row in cross)
        all_slow.extend(slow["items"])
        total_timed += slow["total_timed_generations"]
        run_rows.append({
            "source": trace["source"],
            "line": trace["line"],
            "run_id": trace["run_id"],
            "cross_assignment_count": len(cross),
            "cross_assignment_claims_proposed": sum(row["claims_proposed"] for row in cross),
            "cross_assignment_delivered_findings": _sum_complete(cross, "delivered_findings"),
            "cross_assignment_cost_usd": _r6(_sum_optional(row["cost_usd"] for row in cross)),
            "slow_turn_count": slow["slow_turn_count"],
            "slow_reasoning_turn_count": slow["slow_reasoning_turn_count"],
            "max_duration_s": slow["max_duration_s"],
            "timing_unavailable_invocations": slow["timing_unavailable_invocations"],
        })

    all_slow.sort(key=lambda row: (-row["duration_s"], row["run_id"], row["pointer"]))
    cost_shares = [row["cost_share"] for row in all_cross if row["cost_share"] is not None]
    runs_with_cross = sum(row["cross_assignment_count"] > 0 for row in run_rows)
    zero_claim_runs = sum(
        row["cross_assignment_count"] > 0 and row["cross_assignment_claims_proposed"] == 0 for row in run_rows
    )
    return {
        "scope": scope_label,
        "runs_analyzed": len(traces),
        "cross_assignment_roi": {
            "runs_with_cross_assignment": runs_with_cross,
            "zero_claim_runs": zero_claim_runs,
            "total_cross_assignments": len(all_cross),
            "total_claims_proposed": sum(row["claims_proposed"] for row in all_cross),
            "total_delivered_findings": _sum_complete(all_cross, "delivered_findings"),
            "total_cost_usd": _r6(_sum_optional(row["cost_usd"] for row in all_cross)),
            "mean_cost_share": _r6(sum(cost_shares) / len(cost_shares)) if cost_shares else None,
            **_page(all_cross, offset=offset, limit=limit),
        },
        "slow_reasoning_turns": {
            **_slow_summary(
                all_slow,
                threshold_s=slow_turn_s,
                total_timed=total_timed,
                timing_unavailable=sum(row["timing_unavailable_invocations"] for row in run_rows),
                max_duration_s=max(
                    (row["max_duration_s"] for row in run_rows if row["max_duration_s"] is not None),
                    default=None,
                ),
                extra={"runs_with_slow_reasoning_turns": sum(row["slow_reasoning_turn_count"] > 0 for row in run_rows)},
            ),
            **_page(all_slow, offset=offset, limit=limit),
        },
        "runs": _page(run_rows, offset=offset, limit=limit),
        "interpretation": (
            "Aggregate cross-assignment ROI and slow reasoning-turn counts across observed runs; "
            + _INTERPRETATION_SUFFIX
        ),
    }
