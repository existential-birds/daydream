"""CLI contracts for the standalone parser; no runtime code or private captures required.

Existing recorder tests do not exercise this offline consumer. These cases protect
evidence identity, accounting, and bounded retrieval against realistic transcript traps,
written as real records whose documents are encoded evidence lines.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evidence import reduce
from fixture_evidence import evidence_bytes, v6_record

SCRIPT = Path(__file__).with_name("trace.py")


class TraceCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "capture.jsonl"
        steps = [
            {"step_id": 1, "source": "agent", "extra": {"daydream_phase": "deep"},
             "tool_calls": [
                 {"tool_call_id": "item_1", "function_name": "shell", "arguments": {"command": "pwd"}},
                 {"tool_call_id": "item_2", "function_name": "shell", "arguments": {"command": "bad"}}],
             "observation": {"results": [
                 {"source_call_id": "item_2", "content": "usage", "extra": {"exit_code": 2}},
                 {"source_call_id": "item_1", "content": "/repo", "extra": {"exit_code": 0}}]}},
            {"step_id": 2, "source": "agent", "extra": {"daydream_phase": "merge"},
             "tool_calls": [{"tool_call_id": "item_1", "function_name": "shell",
                             "arguments": {"command": "pwd"}}],
             "observation": {"results": [
                 {"source_call_id": "item_1", "content": "/other", "extra": {"exit_code": 0}}]}},
        ]
        root = {"trajectory_id": "root", "session_id": "run",
                "steps": steps, "extra": {"subtrajectories": [
                    {"invocation_id": "one", "step_ids": [1]},
                    {"invocation_id": "two", "step_ids": [2]}]},
                "final_metrics": {"total_cost_usd": 5, "extra": {
                    "daydream_metric_scope": "whole_run_including_forks"}}}
        child = {"trajectory_id": "child", "steps": [steps[0]], "final_metrics": {"total_cost_usd": 3}}
        self.record = {"schema_version": "daydream.run.v6", "run_id": "run", "outcome": "success",
                       "trajectories": {"status": "available", "value": {
                           "root_trajectory_id": "root", "documents": [child, root]}},
                       "completeness": {"trajectory": "complete"}}
        self.path.write_text("\n" + json.dumps(v6_record(self.record)) + "\n")

    def save(self, *records, suffix=""):
        self.path.write_text("\n".join(json.dumps(v6_record(record)) for record in records) + suffix)

    def cli(self, command, *args, ok=True):
        result = subprocess.run([sys.executable, str(SCRIPT), command, str(self.path), *args],
                                capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0)
        return result.stderr

    def test_reordered_results_and_reused_ids_keep_exact_identity(self):
        report = self.cli("tools", "--doc", "1")
        rows = report["items"]
        self.assertEqual([r["invocation_id"] for r in rows], ["one", "one", "two"])
        self.assertEqual(rows[0]["results"][0]["content"], "/repo")
        self.assertFalse(rows[0]["failed"])
        self.assertTrue(rows[1]["failed"])
        self.assertEqual([r["result_count"] for r in rows], [1, 1, 1])
        self.assertEqual(rows[0]["results"][0]["pointer"],
                         "/trajectories/value/documents/1/view/steps/0/observation/results/1")
        self.assertEqual(rows[2]["results"][0]["content"], "/other")
        self.assertEqual(rows[2]["results"][0]["pointer"],
                         "/trajectories/value/documents/1/view/steps/1/observation/results/0")
        self.assertEqual(report["line"], 2)

    def test_summary_uses_declared_root_without_adding_fork_billing(self):
        report = self.cli("summary")
        self.assertEqual(report["root_trajectory_id"], "root")
        self.assertEqual(report["root_metrics"]["total_cost_usd"], 5)
        self.assertEqual(report["document_count"], 2)
        self.assertEqual(report["tool_call_count"], 5)

    def test_mining_returns_candidates_with_scope_and_error_evidence(self):
        report = self.cli("mine")
        duplicates = [r for r in report["items"] if r["kind"] == "identical_tool_call"]
        self.assertEqual(sorted(r["count"] for r in duplicates), [2, 3])
        pwd = next(r for r in duplicates if r["count"] == 3)
        self.assertEqual(pwd["scope"], "across_trajectories")
        self.assertEqual(len({r["pointer"] for r in pwd["evidence"]}), 3)
        self.assertTrue(any(r["kind"] == "tool_failure" for r in report["items"]))

    def test_window_keeps_decisions_results_and_invocation_boundaries_bounded(self):
        # Mine identifies calls but cannot show whether a later decision recovered.
        doc = self.record["trajectories"]["value"]["documents"][1]
        doc["steps"][0]["message"] = "Investigate the failure " + "x" * 10000
        doc["steps"][0]["observation"]["results"][0]["extra"]["native_payload"] = "z" * 10000
        doc["steps"][1]["message"] = "Changed approach after observing usage"
        doc["steps"][1]["reasoning_content"] = "Fresh verification context " + "y" * 10000
        # The selected range excludes later steps and independent sibling output.
        excluded = {"step_id": 3, "source": "agent", "tool_calls": [
            {"tool_call_id": "excluded", "function_name": "shell", "arguments": {"command": "other scope"}}],
            "observation": {"results": [{"source_call_id": "excluded", "content": "outside-window " * 10000}]}}
        doc["steps"].append(excluded)
        self.record["trajectories"]["value"]["documents"][0]["steps"] = [excluded]
        self.save(self.record)
        anchor = "/trajectories/value/documents/1/view/steps/0/tool_calls/1"
        report = self.cli("window", "--pointer", anchor, "--before", "2", "--after", "1",
                          "--chars", "50", "--evidence-limit", "1")
        self.assertEqual(report["anchor_pointer"], anchor)
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["document_step_count"], 3)
        self.assertEqual([row["invocation_id"] for row in report["items"]], ["one", "two"])
        self.assertEqual(report["items"][0]["tools"]["total"], 2)
        self.assertEqual(report["items"][0]["tools"]["remaining"], 1)
        selected = report["items"][0]["tools"]["items"][0]
        self.assertEqual(selected["pointer"], anchor)
        self.assertEqual(selected["results"][0]["content"], "usage")
        self.assertTrue(selected["failed"])
        self.assertLessEqual(len(selected["results"][0]["extra"]), 50)
        self.assertEqual(report["items"][1]["message"], "Changed approach after observing usage")
        self.assertEqual(report["items"][1]["phase"], "merge")
        self.assertLessEqual(len(report["items"][0]["message"]), 50)
        self.assertLessEqual(len(report["items"][1]["reasoning_content"]), 50)
        self.assertLess(len(json.dumps(report)), 4000)
        self.assertNotIn("outside-window", json.dumps(report))
        page = self.cli("window", "--pointer", anchor, "--after", "1", "--offset", "1", "--limit", "1")
        self.assertEqual(page["items"][0]["step_id"], 2)
        self.assertEqual(page["remaining"], 0)

    def test_window_keeps_anchored_matched_and_unmatched_results_in_recorded_order(self):
        # A later result of a later call needs priority at both bounded levels.
        step = self.record["trajectories"]["value"]["documents"][1]["steps"][0]
        step["observation"]["results"].extend([
            {"source_call_id": "item_2", "content": "late diagnostic", "extra": {"native": "x" * 10000}},
            {"source_call_id": "missing_1", "content": "earlier orphan"},
            {"source_call_id": "missing_2", "content": "anchored orphan", "extra": {"native": "y" * 10000}}])
        self.save(self.record)
        prefix = "/trajectories/value/documents/1/view/steps/0"
        anchor = prefix + "/observation/results/2/extra/native"
        report = self.cli("window", "--pointer", anchor, "--before", "0", "--after", "0",
                          "--chars", "40", "--evidence-limit", "1")
        selected = report["items"][0]["tools"]["items"][0]
        self.assertEqual(selected["tool_call_id"], "item_2")
        self.assertEqual(selected["result_count"], 2)
        self.assertEqual(selected["results_remaining"], 1)
        self.assertEqual(selected["results"][0]["content"], "late diagnostic")
        self.assertLessEqual(len(selected["results"][0]["extra"]), 40)
        ordered = self.cli("window", "--pointer", anchor, "--evidence-limit", "2")["items"][0]["tools"]["items"]
        self.assertEqual([row["tool_call_id"] for row in ordered], ["item_1", "item_2"])
        self.assertEqual([row["content"] for row in ordered[1]["results"]], ["usage", "late diagnostic"])
        anchor = prefix + "/observation/results/4/content"
        report = self.cli("window", "--pointer", anchor, "--evidence-limit", "1", "--chars", "40")
        unmatched = report["items"][0]["unmatched_results"]
        self.assertEqual(unmatched["total"], 2)
        self.assertEqual(unmatched["remaining"], 1)
        self.assertEqual(unmatched["items"][0]["content"], "anchored orphan")
        self.assertLessEqual(len(unmatched["items"][0]["extra"]), 40)

    def test_window_rejects_nonexistent_nonstep_and_invalid_pointers_and_negative_bounds(self):
        # A plausible-looking unresolved suffix must not masquerade as evidence.
        for pointer in ("/trajectories/value/documents/1/view/steps/0/missing", "/run_id"):
            with self.subTest(pointer=pointer):
                self.cli("window", "--pointer", pointer, ok=False)
        self.cli("window", "--pointer", "/trajectories/value/documents/1/view/steps/0", "--before", "-1", ok=False)
        for suffix in ("-1", "00", "+1"):
            pointer = f"/trajectories/value/documents/1/view/steps/0/observation/results/{suffix}/content"
            for command in ("window", "show"):
                with self.subTest(command=command, pointer=pointer):
                    self.cli(command, "--pointer", pointer, ok=False)

    def test_search_and_show_bound_large_strings_and_support_slices(self):
        self.record["original_task"] = {"status": "available", "value": "a" * 10000 + "needle"}
        self.save(self.record, suffix="\n")
        report = self.cli("search", "--query", "needle", "--chars", "40", "--limit", "1")
        self.assertEqual(report["total"], 1)
        self.assertIn("needle", report["items"][0]["excerpt"])
        self.assertLessEqual(len(report["items"][0]["excerpt"]), 40)
        shown = self.cli("show", "--pointer", "/original_task/value", "--offset", "9998", "--chars", "8")
        self.assertEqual(shown["text"], "aaneedle")
        self.assertEqual(shown["total_chars"], 10006)
        # Case folding expands these characters; evidence offsets stay in the source text.
        for prefix in ("ß" * 100, "İ" * 100):
            with self.subTest(prefix=prefix[0]):
                value = prefix + "needle"
                self.record["original_task"]["value"] = value
                self.save(self.record, suffix="\n")
                report = self.cli("search", "--query", "NEEDLE", "--chars", "40")
                row = report["items"][0]
                self.assertEqual(row["match_offset"], len(prefix))
                self.assertEqual(row["excerpt_offset"], len(prefix) - 40 // 3)
                self.assertEqual(row["excerpt"], value[row["excerpt_offset"]:row["excerpt_offset"] + 40])
                self.assertIn("needle", row["excerpt"])

    def test_multiple_records_require_selection_and_bad_json_is_not_silently_skipped(self):
        second = dict(self.record, run_id="other")
        self.save(self.record, second, suffix="\n")
        self.assertIn("select", self.cli("summary", ok=False).lower())
        self.assertEqual(self.cli("summary", "--run-id", "other")["run_id"], "other")
        self.save(self.record, suffix="\n{")
        self.assertIn(":2", self.cli("summary", ok=False))

    def test_physical_line_selects_duplicate_ids_without_accepting_wrong_or_invalid_records(self):
        # Cohorts deduplicate identical IDs; run-id selection alone remains ambiguous.
        encoded = json.dumps(v6_record(self.record))
        self.path.write_text("\n" + encoded + "\n" + encoded + "\n")
        self.assertIn("select", self.cli("summary", "--run-id", "run", ok=False).lower())
        selected = self.cli("summary", "--run-id", "run", "--line", "3")
        self.assertEqual((selected["run_id"], selected["line"]), ("run", 3))
        self.assertEqual(selected["document_count"], 2)
        self.assertEqual(self.cli("summary", "--line", "2")["line"], 2)
        self.assertIn("match", self.cli("summary", "--run-id", "other", "--line", "3", ok=False))
        self.path.write_text("{broken\n" + encoded + "\n\n")
        self.assertEqual(self.cli("summary", "--run-id", "run", "--line", "2")["line"], 2)
        self.assertIn(":1", self.cli("summary", "--line", "1", ok=False))
        for line in ("0", "-1", "3", "4"):
            with self.subTest(line=line):
                self.assertIn("line", self.cli("summary", "--line", line, ok=False))

    def test_standalone_evidence_and_unavailable_trajectories_are_distinguished(self):
        # Embedded evidence is read only when its lines still match their recorded digest.
        tampered = v6_record(self.record)
        document = tampered["trajectories"]["value"]["documents"][1]
        document["evidence_jsonl"] = document["evidence_jsonl"].replace("/repo", "/forged")
        self.path.write_text(json.dumps(tampered))
        self.assertIn("sha256", self.cli("summary", ok=False))
        root = self.record["trajectories"]["value"]["documents"][1]
        self.path.write_bytes(evidence_bytes(root, "run"))
        self.assertEqual(self.cli("summary")["document_count"], 1)
        # Request contexts reduce into the same view Daydream's reader produces.
        contexts = {"a" * 64: {"context_sha256": "a" * 64, "system_prompt": "Review.", "tools": [],
                               "extra": {"redacted": True, "redacted_surfaces": ["tools"]}}}
        with_contexts = {**root, "extra": {**root["extra"], "request_contexts": contexts}}
        self.assertEqual(reduce(evidence_bytes(with_contexts, "run"))[0]["extra"]["request_contexts"], contexts)
        # Recorded steps may carry optional containers as null instead of omitting them.
        for nullable_path in (("extra",), ("steps", 0, "extra"), ("steps", 0, "tool_calls"),
                              ("steps", 0, "observation"),
                              ("steps", 0, "observation", "results", 0, "extra")):
            raw = json.loads(json.dumps(root))
            parent = raw
            for key in nullable_path[:-1]:
                parent = parent[key]
            parent[nullable_path[-1]] = None
            self.path.write_bytes(evidence_bytes(raw, "run"))
            for command in ("summary", "tools", "mine", "timeline"):
                with self.subTest(nullable_path=nullable_path, command=command):
                    self.assertEqual(self.cli(command)["run_id"], "run")
        self.record["trajectories"] = {"status": "unavailable", "reason": "capture failed", "value": None}
        self.save(self.record)
        report = self.cli("summary")
        self.assertEqual(report["document_count"], 0)
        self.assertEqual(report["availability"]["trajectories"]["reason"], "capture failed")

    def test_interrupted_phase_retains_a_retrievable_start_pointer(self):
        doc = self.record["trajectories"]["value"]["documents"][1]
        doc["extra"]["phase_events"] = [
            {"event": "phase_start", "scope_id": "scope", "session_id": "run", "phase": "deep",
             "timestamp": "2026-10-17T00:00:00Z", "metadata": {"reason": "x" * 1000}}]
        self.save(self.record)
        row = next(r for r in self.cli("timeline")["items"] if r["kind"] == "open_phase")
        self.assertEqual(row["trajectory_id"], "root")
        self.assertIsNone(row["duration_s"])
        value = self.cli("show", "--pointer", row["pointer"], "--chars", "2000")
        self.assertEqual(json.loads(value["text"])["metadata"]["reason"], "x" * 1000)

    def test_timeline_bounds_generation_lifecycle_and_preserves_retrieval(self):
        # Completed invocations retain model output; phase-only coverage misses this nested payload.
        doc = self.record["trajectories"]["value"]["documents"][1]
        doc["extra"]["subtrajectories"][0]["generation_lifecycle"] = {
            "drafts": [{"generation_id": "generation-1", "choice_parts": [
                {"type": "text", "text": "x" * 100000}]}]}
        self.save(self.record)
        report = self.cli("timeline", "--doc", "1", "--chars", "40")
        row = next(r for r in report["items"] if r["invocation_id"] == "one")
        self.assertLess(len(json.dumps(report)), 3000)
        self.assertIsInstance(row["generation_lifecycle"], str)
        self.assertLessEqual(len(row["generation_lifecycle"]), 40)
        pointer = row["pointer"] + "/generation_lifecycle/drafts/0/choice_parts/0/text"
        shown = self.cli("show", "--pointer", pointer, "--offset", "99960", "--chars", "40")
        self.assertEqual(shown["total_chars"], 100000)
        self.assertEqual(shown["text"], "x" * 40)
        self.assertEqual(shown["remaining"], 0)

    def test_unmatched_interruption_is_visible_and_dispatch_links_are_not_errors(self):
        doc = self.record["trajectories"]["value"]["documents"][1]
        doc["steps"].append({"step_id": 3, "observation": {"results": [
            {"source_call_id": None, "content": "[interrupted]", "extra": {"status": "interrupted"}},
            {"subagent_trajectory_ref": [{"trajectory_id": "child"}]}]}})
        result = doc["steps"][-1]["observation"]["results"][0]
        for references in ({}, {"subagent_trajectory_ref": None}, {"subagent_trajectory_ref": []}):
            with self.subTest(references=references):
                result.update(references)
                self.save(self.record)
                report = self.cli("tools", "--doc", "1")
                self.assertEqual(report["unmatched_results"]["total"], 1)
                row = report["unmatched_results"]["items"][0]
                self.assertTrue(row["failed"])
                self.assertEqual(row["pointer"],
                                 "/trajectories/value/documents/1/view/steps/2/observation/results/0")
                report = self.cli("mine", "--doc", "1")
                self.assertTrue(any(r["kind"] == "unmatched_result_failure" for r in report["items"]))

    def test_measure_reports_cross_assignment_roi_and_slow_reasoning_turns(self):
        cross_doc = {
            "trajectory_id": "cross-fork",
            "parent_trajectory_id": "root",
            "session_id": "run",
            "steps": [
                {"step_id": 1, "source": "user", "extra": {"daydream_phase": "review"},
                 "message": 'tok Committed review assignment: {"kind":"cross_assignment","work":{"work_id":"work:6"}}'},
                {"step_id": 2, "source": "agent", "extra": {"daydream_phase": "review"},
                 "tool_calls": [
                     {"tool_call_id": "c1", "function_name": "review_source", "arguments": {"target_id": None}},
                     {"tool_call_id": "c2", "function_name": "structured_output",
                      "arguments": {"targets": [], "claims": [{"uid": "", "title": "Cross bug"}]}},
                 ],
                 "observation": {"results": [
                     {"source_call_id": "c1", "content": "{}"},
                     {"source_call_id": "c2",
                      "content": json.dumps({"admitted": {"claims": [{"uid": "run:claim:1"}]}})},
                 ]}},
            ],
            "extra": {
                # Multi-interval document: invocation has production Invocation.summary() shape (no scope_id/stage)
                # and must join by phase + timestamp containment to committed-cross-assignment, not discovery.
                "phase_events": [
                    {"event": "phase_start", "session_id": "run", "scope_id": "scope-disc", "phase": "review",
                     "timestamp": "2026-10-17T00:00:00Z", "metadata": {"stage": "committed-discovery"}},
                    {"event": "phase_end", "session_id": "run", "scope_id": "scope-disc", "phase": "review",
                     "timestamp": "2026-10-17T00:00:20Z", "metadata": {"stage": "committed-discovery"}},
                    {"event": "phase_start", "session_id": "run", "scope_id": "scope-cross", "phase": "review",
                     "timestamp": "2026-10-17T00:00:20Z", "metadata": {"stage": "committed-cross-assignment"}},
                    {"event": "phase_end", "session_id": "run", "scope_id": "scope-cross", "phase": "review",
                     "timestamp": "2026-10-17T00:01:35Z", "metadata": {"stage": "committed-cross-assignment"}},
                ],
                "subtrajectories": [{
                    "trajectory_id": "cross-fork",
                    "invocation_id": "inv-cross",
                    "phase": "review",
                    "started_at": "2026-10-17T00:00:22Z",
                    "ended_at": "2026-10-17T00:01:30Z",
                    "step_ids": [1, 2],
                    "generation_lifecycle": {
                        "drafts": [
                            {"generation_id": "g-fast", "duration_ns": 12_000_000_000, "model_name": "m",
                             "finish_reason": "tool_calls", "usage": {"output_tokens": 200, "reasoning_tokens": 50,
                                                                      "cost_usd": 0.05},
                             "choice_parts": [{"kind": "reasoning", "text": "quick"},
                                              {"kind": "tool_call", "call_id": "tc0", "name": "read", "arguments": {}}]},
                            {"generation_id": "g-slow", "duration_ns": 45_500_000_000, "model_name": "m",
                             "finish_reason": "tool_calls", "usage": {"output_tokens": 2400, "reasoning_tokens": 2100,
                                                                      "cost_usd": 0.45},
                             "choice_parts": [{"kind": "reasoning", "text": "spiral " * 20},
                                              {"kind": "tool_call", "call_id": "tc1", "name": "review_source",
                                               "arguments": {}}]},
                        ],
                    },
                }],
            },
            "final_metrics": {"total_cost_usd": 1.25, "total_prompt_tokens": 5000,
                              "total_completion_tokens": 2600, "extra": {"reasoning_tokens": 2150}},
        }
        root = json.loads(json.dumps(self.record["trajectories"]["value"]["documents"][1]))
        root.setdefault("extra", {}).setdefault("phase_events", []).extend([
            {"event": "phase_start", "session_id": "run", "scope_id": "scope-chal", "phase": "challenge",
             "timestamp": "2026-10-17T00:02:00Z", "metadata": {"stage": "committed-challenge"}},
            {"event": "phase_end", "session_id": "run", "scope_id": "scope-chal", "phase": "challenge",
             "timestamp": "2026-10-17T00:03:00Z", "metadata": {"stage": "committed-challenge"}},
        ])
        root["extra"]["subtrajectories"].append({
            "trajectory_id": "root",
            "invocation_id": "inv-challenge",
            "phase": "challenge",
            "started_at": "2026-10-17T00:02:05Z",
            "ended_at": "2026-10-17T00:02:55Z",
            "step_ids": [],
            "generation_lifecycle": {
                "drafts": [
                    # Production kind="reasoning" with no usage.reasoning_tokens proves choice_parts drives has_reasoning.
                    {"generation_id": "g-chal-reason", "duration_ns": 38_000_000_000, "model_name": "m",
                     "finish_reason": "tool_calls", "usage": {"output_tokens": 500, "cost_usd": 0.20},
                     "choice_parts": [{"kind": "reasoning", "text": "deep check " * 10},
                                      {"kind": "tool_call", "call_id": "tc2", "name": "read", "arguments": {}}]},
                    # Absent choice_parts must report None (never fabricated 0) for reasoning_chars and tool_calls.
                    {"generation_id": "g-chal-noparts", "duration_ns": 33_000_000_000, "model_name": "m",
                     "finish_reason": "stop", "usage": {"output_tokens": 120, "cost_usd": 0.10}},
                ],
            },
        })
        self.record["trajectories"]["value"]["documents"] = [cross_doc, root]
        self.record["findings"] = {"status": "available", "value": {"items": [{"item_uid": "run:item:1"}]}}
        self.save(self.record)

        report = self.cli("measure", "--slow-turn-s", "30")
        roi = report["cross_assignment_roi"]
        self.assertEqual(roi["count"], 1)
        self.assertEqual(roi["zero_claim_count"], 0)
        self.assertEqual(roi["total_claims_proposed"], 1)
        self.assertEqual(roi["total_delivered_findings"], 1)
        self.assertEqual(roi["total_cost_usd"], 1.25)
        entry = roi["items"][0]
        self.assertEqual(entry["work_id"], "work:6")
        self.assertEqual(entry["duration_s"], 75.0)
        self.assertEqual(entry["cost_share"], 0.25)
        self.assertEqual(entry["reasoning_tokens"], 2150)

        slow = report["slow_reasoning_turns"]
        self.assertEqual(slow["total_timed_generations"], 4)
        self.assertEqual(slow["slow_turn_count"], 3)
        self.assertEqual(slow["slow_reasoning_turn_count"], 2)
        self.assertEqual(slow["max_duration_s"], 45.5)
        self.assertEqual(slow["slow_turn_cost_usd"], 0.75)
        # Root's original two invocations have no generation_lifecycle timing, reported honestly instead of invented.
        self.assertEqual(slow["timing_unavailable_invocations"], 2)
        by_gen = {item["generation_id"]: item for item in slow["items"]}
        self.assertEqual(by_gen["g-slow"]["stage"], "committed-cross-assignment")
        self.assertEqual(by_gen["g-slow"]["reasoning_tokens"], 2100)
        self.assertEqual(by_gen["g-slow"]["reasoning_chars"], 140)
        self.assertEqual(by_gen["g-slow"]["tool_calls"], 1)
        self.assertTrue(by_gen["g-slow"]["has_reasoning"])
        self.assertEqual(by_gen["g-chal-reason"]["stage"], "committed-challenge")
        self.assertIsNone(by_gen["g-chal-reason"]["reasoning_tokens"])
        self.assertEqual(by_gen["g-chal-reason"]["reasoning_chars"], 110)
        self.assertEqual(by_gen["g-chal-reason"]["tool_calls"], 1)
        self.assertTrue(by_gen["g-chal-reason"]["has_reasoning"])
        self.assertIsNone(by_gen["g-chal-noparts"]["reasoning_chars"])
        self.assertIsNone(by_gen["g-chal-noparts"]["tool_calls"])
        self.assertFalse(by_gen["g-chal-noparts"]["has_reasoning"])
        # Exact RFC 6901 pointer resolves back to the recorded draft.
        shown = self.cli("show", "--pointer", by_gen["g-slow"]["pointer"], "--chars", "1000")
        self.assertEqual(json.loads(shown["text"])["generation_id"], "g-slow")

        # Directory & cohort manifest aggregation across multiple runs, including a sibling evidence.jsonl.
        zero_cross = json.loads(json.dumps(cross_doc))
        zero_cross["session_id"] = "run-2"
        zero_cross["steps"][1]["tool_calls"][1]["arguments"] = {"targets": [], "claims": []}
        zero_cross["steps"][1]["observation"]["results"][1]["content"] = json.dumps({"admitted": {"claims": []}})
        zero_cross["extra"]["subtrajectories"][0]["generation_lifecycle"]["drafts"] = [
            {"generation_id": "g-non-reason", "duration_ns": 35_000_000_000, "model_name": "m",
             "finish_reason": "stop", "usage": {"output_tokens": 100},
             "choice_parts": [{"kind": "text", "text": "ok"}]}
        ]
        second = {"schema_version": "daydream.run.v6", "run_id": "run-2", "outcome": "success",
                  "captured_at": "2026-10-17T01:00:00Z",
                  "trajectories": {"status": "available", "value": {
                      "root_trajectory_id": "root-2",
                      "documents": [zero_cross, {"trajectory_id": "root-2", "session_id": "run-2", "steps": [],
                                                 "final_metrics": {"total_cost_usd": 5.0}}]}},
                  "completeness": {"trajectory": "complete"}}
        self.record["captured_at"] = "2026-10-17T00:00:00Z"
        self.save(self.record, second)
        # Sibling standalone evidence document in the same directory must not abort directory mode.
        standalone_doc = json.loads(json.dumps(zero_cross))
        standalone_doc["session_id"] = "run-standalone"
        standalone_doc["trajectory_id"] = "standalone-root"
        standalone_doc["parent_trajectory_id"] = None
        (Path(self.temp.name) / "evidence.jsonl").write_bytes(evidence_bytes(standalone_doc, "run-standalone"))
        # A pre-v6 capture is skipped by name rather than silently contributing nothing.
        (Path(self.temp.name) / "legacy.jsonl").write_text(json.dumps({**second, "schema_version": "daydream.run.v5"}))

        dir_proc = subprocess.run([sys.executable, str(SCRIPT), "measure", self.temp.name, "--slow-turn-s", "30"],
                                  capture_output=True, text=True)
        self.assertEqual(dir_proc.returncode, 0, dir_proc.stderr)
        agg = json.loads(dir_proc.stdout)
        self.assertEqual(agg["runs_analyzed"], 3)
        self.assertEqual([Path(entry["source"]).name for entry in agg["skipped_files"]], ["legacy.jsonl"])
        self.assertEqual(agg["cross_assignment_roi"]["runs_with_cross_assignment"], 3)
        self.assertEqual(agg["cross_assignment_roi"]["zero_claim_runs"], 2)
        self.assertEqual(agg["cross_assignment_roi"]["total_claims_proposed"], 1)
        self.assertEqual(agg["cross_assignment_roi"]["total_delivered_findings"], 1)
        self.assertEqual(agg["slow_reasoning_turns"]["slow_turn_count"], 5)
        self.assertEqual(agg["slow_reasoning_turns"]["slow_reasoning_turn_count"], 2)
        self.assertEqual(agg["slow_reasoning_turns"]["runs_with_slow_reasoning_turns"], 1)

        # --phase filters consistently in directory mode and manifest mode.
        dir_chal = subprocess.run(
            [sys.executable, str(SCRIPT), "measure", self.temp.name, "--phase", "challenge", "--slow-turn-s", "30"],
            capture_output=True, text=True,
        )
        self.assertEqual(dir_chal.returncode, 0, dir_chal.stderr)
        chal_agg = json.loads(dir_chal.stdout)
        self.assertEqual(chal_agg["cross_assignment_roi"]["total_cross_assignments"], 0)
        self.assertEqual(chal_agg["slow_reasoning_turns"]["slow_turn_count"], 2)
        self.assertEqual(chal_agg["slow_reasoning_turns"]["slow_reasoning_turn_count"], 1)

        cohort_script = Path(__file__).with_name("cohort.py")
        manifest_path = Path(self.temp.name) / "manifest.json"
        sel = subprocess.run([sys.executable, str(cohort_script), "select", str(self.path)],
                             capture_output=True, text=True)
        self.assertEqual(sel.returncode, 0, sel.stderr)
        manifest_path.write_text(sel.stdout, encoding="utf-8")
        coh_proc = subprocess.run(
            [sys.executable, str(SCRIPT), "measure", "--manifest", str(manifest_path), "--phase", "review"],
            capture_output=True, text=True,
        )
        self.assertEqual(coh_proc.returncode, 0, coh_proc.stderr)
        coh = json.loads(coh_proc.stdout)
        self.assertEqual(coh["scope"], "cohort")
        self.assertEqual(coh["runs_analyzed"], 2)
        self.assertEqual(coh["cross_assignment_roi"]["zero_claim_runs"], 1)
        self.assertEqual(coh["slow_reasoning_turns"]["slow_turn_count"], 2)
        self.assertEqual(coh["slow_reasoning_turns"]["slow_reasoning_turn_count"], 1)

        # Unsupported single-run flags are rejected explicitly in directory and --manifest aggregate modes.
        for base_cmd in ([self.temp.name], ["--manifest", str(manifest_path)]):
            for bad_flags in (["--run-id", "run"], ["--line", "1"], ["--doc", "0"]):
                bad = subprocess.run([sys.executable, str(SCRIPT), "measure", *base_cmd, *bad_flags],
                                     capture_output=True, text=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn(bad_flags[0], bad.stderr)
        self.cli("measure", "--slow-turn-s", "0", ok=False)

    def test_measure_recovers_reasoning_and_tool_calls_from_step_when_choice_parts_absent(self):
        # Deduplicated drafts (#2079) omit choice_parts; measure joins step.extra.generation.generation_id.
        dedup_doc = {
            "trajectory_id": "dedup-root",
            "session_id": "run-dedup",
            "steps": [
                {"step_id": 1, "source": "agent", "reasoning_content": "careful " * 10,
                 "tool_calls": [
                     {"tool_call_id": "tc1", "function_name": "read", "arguments": {"path": "a.py"}},
                     {"tool_call_id": "tc2", "function_name": "grep", "arguments": {"pattern": "foo"}},
                 ],
                 "extra": {"daydream_phase": "review",
                           "generation": {"generation_id": "g-step-reason", "duration_ns": 42_000_000_000}}},
                {"step_id": 2, "source": "agent", "message": "plain answer",
                 "extra": {"daydream_phase": "review",
                           "generation": {"generation_id": "g-step-plain", "duration_ns": 31_000_000_000}}},
            ],
            "extra": {
                "subtrajectories": [{
                    "trajectory_id": "dedup-root",
                    "invocation_id": "inv-dedup",
                    "phase": "review",
                    "step_ids": [1, 2],
                    "generation_lifecycle": {
                        "drafts": [
                            {"generation_id": "g-step-reason", "duration_ns": 42_000_000_000, "model_name": "m",
                             "finish_reason": "tool_calls", "usage": {"output_tokens": 300, "cost_usd": 0.15}},
                            {"generation_id": "g-step-plain", "duration_ns": 31_000_000_000, "model_name": "m",
                             "finish_reason": "stop", "usage": {"output_tokens": 50, "cost_usd": 0.02}},
                            {"generation_id": "g-unmatched", "duration_ns": 35_000_000_000, "model_name": "m",
                             "finish_reason": "stop", "usage": {"output_tokens": 40, "cost_usd": 0.01}},
                        ],
                    },
                }],
            },
            "final_metrics": {"total_cost_usd": 0.18},
        }
        rec = {"schema_version": "daydream.run.v6", "run_id": "run-dedup", "outcome": "success",
               "trajectories": {"status": "available", "value": {
                   "root_trajectory_id": "dedup-root", "documents": [dedup_doc]}},
               "completeness": {"trajectory": "complete"}}
        self.save(rec)
        slow = self.cli("measure", "--slow-turn-s", "30")["slow_reasoning_turns"]
        self.assertEqual(slow["slow_turn_count"], 3)
        self.assertEqual(slow["slow_reasoning_turn_count"], 1)
        by_gen = {item["generation_id"]: item for item in slow["items"]}
        self.assertEqual(by_gen["g-step-reason"]["reasoning_chars"], 80)
        self.assertEqual(by_gen["g-step-reason"]["tool_calls"], 2)
        self.assertTrue(by_gen["g-step-reason"]["has_reasoning"])
        self.assertEqual(by_gen["g-step-plain"]["reasoning_chars"], 0)
        self.assertEqual(by_gen["g-step-plain"]["tool_calls"], 0)
        self.assertFalse(by_gen["g-step-plain"]["has_reasoning"])
        self.assertIsNone(by_gen["g-unmatched"]["reasoning_chars"])
        self.assertIsNone(by_gen["g-unmatched"]["tool_calls"])
        self.assertFalse(by_gen["g-unmatched"]["has_reasoning"])


if __name__ == "__main__":
    unittest.main()
