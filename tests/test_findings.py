"""Strict current findings envelopes, atomic writes, and production Phase A exports."""

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from daydream.findings import (
    IMMUTABLE_FINDINGS_SCHEMA_VERSION,
    MAX_ARTIFACT_BYTES,
    FindingsValidationError,
    load_findings_artifact,
    write_findings_artifact,
)
from daydream.fix.models import ExecutionKey, PackageFacts, TestPassed
from tests.harness.review_result import findings_artifact, terminal_result

if TYPE_CHECKING:
    import os

_FINDING = {"fingerprint": "f" * 64, "path": "a.py", "line": 12, "placement": "inline", "title": "T", "body": "B",
            "severity": "high", "confidence": "HIGH"}  # fmt: skip


def _load(path: Path, *, head_sha: str = "h" * 40) -> Any:  # noqa: ANN401 -- FindingsArtifact or a raised error
    return load_findings_artifact(path, expected_repo="o/r", expected_pr_number=7, expected_head_sha=head_sha)


def immutable_findings_artifact(
    findings: list[dict[str, Any]] | None = None, *, state: str = "complete"
) -> dict[str, Any]:
    """A trusted synthetic input keeps original PR commits outside local attribution."""
    immutable: dict[str, Any] = {
        "schema_version": 1,
        "provenance": {"repository": "o/r", "pr_number": 7, "head_sha": "a" * 40, "requested_base_sha": "b" * 40,
                       "comparison_base_sha": "c" * 40, "title": "Historical PR title", "body": "Historical PR body",
                       "context": ""},
        "materialization": {"kind": "synthetic", "head_sha": "1" * 40, "requested_base_sha": "2" * 40,
                            "comparison_base_sha": "2" * 40, "head_tree_sha": "3" * 40, "comparison_tree_sha": "4" * 40,
                            "review_diff_key": "6" * 64, "bundle_sha256": "7" * 64},
    }  # fmt: skip
    terminal = terminal_result(state, head_sha=immutable["materialization"]["head_sha"])
    terminal["analyzed_revision"].update(kind="immutable", merge_base_sha="2" * 40, diff_key="6" * 64)
    return findings_artifact(findings or [], schema_version=IMMUTABLE_FINDINGS_SCHEMA_VERSION, head_sha="a" * 40,
                             terminal_result=terminal, immutable_input=immutable)  # fmt: skip


def test_invalid_artifacts_never_replace_prior_output(tmp_path: Path) -> None:
    """Schema, coverage and immutable-binding violations fail before the prior bytes are touched."""
    write_findings_artifact(tmp_path / "valid.json", immutable_findings_artifact())
    mutations: list[Any] = [
        lambda a: a.update(head_sha="d" * 40),
        lambda a: a["terminal_result"]["analyzed_revision"].update(merge_base_sha="d" * 40),
        lambda a: a.pop("immutable_input"),
        lambda a: a.pop("terminal_result"),
        lambda a: a["terminal_result"]["analyzed_revision"].update(kind="worktree"),
        lambda a: a["terminal_result"].pop("phases"),
        lambda a: a.update(
            review_context={"verification": {"status": "unknown", "value": None}, "author_reported": None}
        ),
        lambda a: a.update(findings=[_FINDING], terminal_result=terminal_result("failed", projection_valid=False)),
    ]
    path = tmp_path / "prior.json"
    path.write_bytes(b"prior completed output")
    for index, mutate in enumerate(mutations):
        artifact = immutable_findings_artifact() if index < 3 else findings_artifact()
        mutate(artifact)
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(path, artifact)
        assert path.read_bytes() == b"prior completed output"


def test_coverage_notice_and_untrusted_input_rejection(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    write_findings_artifact(path, findings_artifact([_FINDING]))
    loaded = _load(path)
    assert loaded.analysis_complete
    assert loaded.coverage_notice == ()
    assert loaded.findings[0].posted_line == 12
    with pytest.raises(FindingsValidationError, match="head_sha"):
        _load(path, head_sha="d" * 40)
    path.write_text(json.dumps(findings_artifact(terminal_result=terminal_result("incomplete"))))
    assert _load(path).coverage_notice == (
        "Review analysis is incomplete; required coverage was not completed (backend_failure).",
    )
    # Truncated, too deeply nested, unencodable, and earlier-release (schema 2) artifacts are never read as current.
    earlier = json.dumps(findings_artifact([{**_FINDING, "is_cross_stack": False}], schema_version=2))
    unencodable = json.dumps(findings_artifact(run_info="\ud800"))
    for raw, message in (('{"schema_version": 2', "parse"), ("[" * 2000 + "0" + "]" * 2000, "artifact"),
                         (unencodable, "encoding"), (earlier, "version 2")):  # fmt: skip
        path.write_text(raw)
        with pytest.raises(FindingsValidationError, match=message):
            _load(path)
    path.write_bytes(b"\xff")
    with pytest.raises(FindingsValidationError, match="read failed"):
        _load(path)


def test_oversized_input_is_bounded_before_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("[" + " " * MAX_ARTIFACT_BYTES)
    with monkeypatch.context() as unparsed:
        unparsed.setattr(json, "loads", lambda *_a, **_k: pytest.fail("Oversized raw input reached JSON parsing"))
        with pytest.raises(FindingsValidationError, match="size"):
            _load(path)
    path.write_text("{}")
    real_stat, real_open, read_sizes = Path.stat, Path.open, list[int]()

    def grow_after_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:  # noqa: ANN401
        metadata = real_stat(self, *args, **kwargs)
        if self == path:
            self.write_bytes(b"x" * (MAX_ARTIFACT_BYTES + 1))
        return metadata

    def observed_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        stream: Any = real_open(self, mode, *args, **kwargs)
        if self == path and mode == "rb":
            real_read = stream.read

            def observed_read(size: int = -1) -> bytes:
                read_sizes.append(size)
                return bytes(real_read(size))

            stream.read = observed_read
        return stream

    monkeypatch.setattr(Path, "stat", grow_after_stat)
    monkeypatch.setattr(Path, "open", observed_open)
    with pytest.raises(FindingsValidationError, match="size"):
        _load(path)
    assert read_sizes == [MAX_ARTIFACT_BYTES + 1], "Bound the actual read before decode or parsing"


def test_failed_write_preserves_prior_bytes_and_leaves_no_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "atomic.json"
    path.write_bytes(b"prior current result")
    with monkeypatch.context() as serializer:
        serializer.setattr(json, "dumps", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("cannot serialize")))
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(path, findings_artifact())
    assert path.read_bytes() == b"prior current result"
    path.unlink()
    with pytest.raises(FindingsValidationError, match="size"):
        write_findings_artifact(path, findings_artifact(run_info="é" * (MAX_ARTIFACT_BYTES // 2)))
    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def _size(artifact: dict[str, Any]) -> int:
    return len((json.dumps(artifact, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def test_optional_context_fits_remaining_budget_without_changing_findings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optional context and warnings cannot block a valid canonical handoff or weaken its byte cap."""
    key = ExecutionKey(session_id="s", argv=("uv", "run", "pytest"), tree_key="t", head_sha="h" * 40,
                       package=PackageFacts(runner="uv", interpreter=None, config_digest="d" * 64))  # fmt: skip
    verdict = {"runs": [TestPassed(key=key, output_tree_key="t").model_dump(mode="json")]}
    context = {"verification": {"status": "available", "value": {"test-verdict.json": verdict}},
               "author_reported": {"source": "pull_request_body", "head_sha": "h" * 40, "body": "b" * 4096,
                                   "truncated": True}}  # fmt: skip
    valid = findings_artifact([_FINDING])
    # Trim: dropping the author's prose alone fits, and verification survives.
    trimmed = valid | {"review_context": context | {"author_reported": None}}
    with monkeypatch.context() as capped:
        capped.setattr("daydream.findings.MAX_ARTIFACT_BYTES", _size(trimmed))
        write_findings_artifact(tmp_path / "trimmed.json", valid | {"review_context": copy.deepcopy(context)})
    assert json.loads((tmp_path / "trimmed.json").read_text()) == trimmed
    # Omit: core exactly fills the cap, so all optional context is dropped without mutating the input.
    core = valid | {"run_info": ""}
    core["run_info"] = "x" * (MAX_ARTIFACT_BYTES - _size(core))
    path = tmp_path / "fitted.json"
    write_findings_artifact(path, core | {"review_context": context})
    assert path.stat().st_size == MAX_ARTIFACT_BYTES
    assert json.loads(path.read_text()) == core
    assert _load(path).analysis_complete
    assert context["author_reported"] is not None
    assert "Optional review context omitted" in caplog.text
    # Warnings go last, only while still over.
    warned = core | {"review_warnings": ["challenge: host_wall_budget_exhaustion"]}
    fits = warned | {"run_info": core["run_info"][_size(warned) - _size(core) :]}
    write_findings_artifact(path, fits | {"review_context": context})
    assert json.loads(path.read_text()) == fits
    write_findings_artifact(path, warned | {"review_context": context})
    assert json.loads(path.read_text()) == core
    assert "Optional review context, review warnings omitted" in caplog.text
