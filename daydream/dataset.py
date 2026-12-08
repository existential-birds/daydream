"""Versioned JSONL evidence and content-pinned private local snapshots."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import uuid4

from jsonschema import Draft202012Validator
from pydantic import JsonValue, TypeAdapter

from daydream.artifacts.fs import create_private_directory, projection_path
from daydream.artifacts.models import ArtifactVisibilityError
from daydream.evidence.journal import compatible_invocation_summary, read_document_view
from daydream.evidence.models import DOCUMENT_SUFFIX, run_document_path, sibling_document_path, siblings_directory
from daydream.json_utils import _fsync_directory, _publish_staged, atomic_write_bytes, canonical_json
from daydream.training.adjudication.precedence import effective_adjudication
from daydream.training.labeler_versions import reply_evidence_digest


class StoreError(ValueError):
    """Value-free, actionable failure at the public record-store boundary."""
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"local record store: {code}")


def _timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
        if result.tzinfo is None:
            raise ValueError
        return result
    except (TypeError, ValueError):
        raise StoreError("invalid_temporal_cutoff") from None


Record = dict[str, Any]
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue, config={"strict": True, "allow_inf_nan": False})
_MODEL_AUTHOR_RE = re.compile(
    r"(?:^|[-_])(?:claude|gpt|llm|model|classifier|anthropic|openai|codex|gemini)(?:$|[-_0-9])", re.IGNORECASE)


def _object(*, optional: tuple[str, ...] = (), extra: bool = False, **properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "additionalProperties": extra,
            "required": [name for name in properties if name not in optional]}


def _array(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


RUN_SCHEMA_VERSION = "daydream.run.v6"
_STRING, _BOOL, _MAP = {"type": "string"}, {"type": "boolean"}, {"type": "object"}
_ID = {"type": "string", "minLength": 1}
_SHA = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
_ITEM = _object(extra=True, item_uid=_ID, source_uids=_array(_ID), fingerprint=_SHA)
_RUN_PAYLOADS = {
    "original_task": _object(optional=("source_diff_sha256", "redaction"),
        analyzed_revision=_object(optional=("pr_base_sha", "source_id"), head_sha=_ID, merge_base_sha=_ID, diff_key=_ID,
                                  pr_base_sha=_nullable(_STRING), source_id=_SHA),
        diff=_STRING, diff_sha256=_SHA, source_diff_sha256=_nullable(_SHA), redaction=_nullable(_MAP),
        repository=_object(repo_slug=_nullable(_STRING), remote_url=_nullable(_STRING), host=_nullable(_STRING)),
        pr=_object(number=_nullable({"type": "integer", "minimum": 1}), repo=_nullable(_STRING)),
        changed_files=_array(_STRING),
        input_scope={"enum": ["committed", "committed_and_tracked_worktree", "captured_working"]},
        dirty_tracked=_nullable(_BOOL), untracked_files_included=_BOOL),
    "final_state": _object(optional=("source_id",), head_sha=_nullable(_STRING), source_id=_SHA),
    "recommended_patch": _object(optional=("source_sha256",), patch=_STRING, sha256=_SHA,
        source_sha256=_nullable(_SHA), capture=_nullable(_MAP)),
    "trajectories": _object(documents={**_array(_MAP), "minItems": 1}, root_trajectory_id=_ID,
                            status={"enum": ["complete", "partial"]}, cutoff_at=_STRING),
    "findings": _object(optional=("candidate_claims", "confidence", "risk"), items=_array(_ITEM),
                        terminal_coverage=_nullable(_MAP), candidate_claims=_array(_MAP),
                        confidence=_nullable(_MAP), risk=_nullable(_MAP)),
    "verification": {**_object(extra=True), "minProperties": 1},
}
_AVAILABILITY = {"enum": ["available", "unavailable", "unproduced", "withheld", "failed"]}
_EVIDENCE = _object(optional=("value", "reason"), status=_AVAILABILITY, value={}, reason=_nullable(_STRING))
_EVIDENCE["if"] = {"properties": {"status": {"const": "available"}}}
_EVIDENCE["then"] = {"required": ["value"], "properties": {"value": {"not": {"type": "null"}}}}
_EVIDENCE["else"] = {"properties": {"value": {"type": "null"}}}
_RUN_SCHEMA = _object(schema_version={"const": RUN_SCHEMA_VERSION}, run_id=_ID, captured_at=_STRING,
    outcome={"enum": ["success", "failed", "interrupted"]}, provenance=_MAP, completeness=_MAP,
    trace_id=_nullable(_STRING))
_RUN_SCHEMA["properties"].update({name: {"allOf": [_EVIDENCE, {
    "if": {"properties": {"status": {"const": "available"}}},
    "then": {"properties": {"value": payload}}}]} for name, payload in _RUN_PAYLOADS.items()})
_RUN_SCHEMA["required"].extend(_RUN_PAYLOADS)
_CORRECTION = _object(optional=("body_sha256", "text", "captured_sha256", "redaction_provenance", "reason"),
    status=_AVAILABILITY, source_reply_id=_ID, body_sha256=_nullable(_SHA),
    text=_nullable(_STRING), captured_sha256=_nullable(_SHA), redaction_provenance=_MAP, reason=_nullable(_STRING))
_REPLY_CAPTURE = _object(optional=("text", "captured_sha256", "redaction_provenance", "reason",
    "created_at", "updated_at", "html_url", "in_reply_to_id"),
    status=_AVAILABILITY, source_reply_id=_ID, body_sha256=_SHA,
    text=_nullable(_STRING), captured_sha256=_nullable(_SHA), redaction_provenance=_MAP, reason=_nullable(_STRING),
    created_at=_STRING, updated_at=_STRING, html_url=_STRING, in_reply_to_id=_ID)
_OBSERVATION_SCHEMA = _object(
    optional=("item_uid", "classifier_version", "correction", "reply_captures", "evidence_digest_scheme",
              "review_required"),
    schema_version={"const": "daydream.observation.v4"}, observation_id=_ID, run_id=_ID,
    item_uid=_nullable(_STRING), valid_at=_STRING, observed_at=_STRING, source=_ID, author=_ID,
    role={"enum": ["rater", "adjudicator", "model-suggested", "automatic"]}, policy_version=_ID, rubric_version=_ID,
    classifier_version=_nullable(_STRING), evidence_digest=_SHA, semantic_evidence={},
    correction=_nullable(_CORRECTION), reply_captures=_array(_REPLY_CAPTURE),
    evidence_digest_scheme={"enum": ["canonical-json-v1", "reply-evidence-v1"]}, review_required=_BOOL,
    payload={"oneOf": [
        _object(type={"const": "run-label"}, label={"enum": ["accepted", "rejected", "contested", "unknown"]}),
        _object(optional=("record_id",), type={"const": "finding-judgment"},
                disposition={"enum": ["accepted", "rejected", "ambiguous", "unanswered", "missing", "unknown"]},
                rationale=_ID, record_id=_nullable(_SHA)),
        _object(type={"const": "enrichment"}, kind={"enum": ["pr", "base"]}, evidence=_EVIDENCE)]})
_HARVEST_ANNOTATION = _object(
    labels=_array(_STRING), pr_state=_nullable(_STRING), valid_at=_nullable(_STRING),
    evidence_sha=_nullable(_STRING), rubric_json=_nullable(_STRING),
    reply_classifier_version=_nullable(_STRING), reply_evidence_digest=_nullable(_SHA))
_OBSERVATION_SCHEMA["properties"]["payload"]["oneOf"].append(_object(
    type={"const": "harvest-annotation"}, annotation=_HARVEST_ANNOTATION, labeler_policy_version=_ID))
_MEMBER = _object(identity=_ID, record_digest=_SHA, shard={"type": "string", "pattern": "^[a-f0-9]{64}\\.jsonl$"},
                  shard_digest=_SHA)
_SNAPSHOT_SCHEMA = _object(schema_version={"const": "daydream.snapshot.v2"}, snapshot_id=_SHA,
    observed_before=_STRING, valid_before=_nullable(_STRING), runs=_array(_MEMBER), observations=_array(_MEMBER),
    source=_nullable(_object(repository=_ID, revision={"type": "string", "pattern": "^[a-f0-9]{40}$"},
                             manifest_sha256=_nullable(_SHA))))
_VALIDATORS = {RUN_SCHEMA_VERSION: Draft202012Validator(_RUN_SCHEMA),
               "daydream.observation.v4": Draft202012Validator(_OBSERVATION_SCHEMA),
               "daydream.snapshot.v2": Draft202012Validator(_SNAPSHOT_SCHEMA)}


class _InvalidRecord(ValueError):
    """A record failed current-format validation; the message stays value-free."""


_REJECTED = (_InvalidRecord, RecursionError, OverflowError)


@contextmanager
def _invalid(name: str) -> Iterator[None]:
    try:
        yield
    except (ValueError, TypeError, KeyError, UnicodeError) as error:
        field = "schema_version" if str(error) == "schema_version" else "record"
        raise _InvalidRecord(f"invalid {name}: {field}") from None


def _parse(raw: Mapping[str, Any] | str | bytes, version: str) -> Record:
    name = "ObservationRecord" if version.startswith("daydream.observation.") else (
        "RunRecord" if version == RUN_SCHEMA_VERSION else "Snapshot")
    with _invalid(name):
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
        if not isinstance(value, dict) or value.get("schema_version") != version or version not in _VALIDATORS:
            raise ValueError("schema_version")
        _JSON.validate_python(value)
        evidence_default = {"status": "unproduced", "value": None, "reason": None}
        if version == RUN_SCHEMA_VERSION:
            value = {"provenance": {}, "completeness": {}, "trace_id": None, **value}
            for field in _RUN_PAYLOADS:
                value[field] = {**evidence_default, **value.get(field, {})}
            _timestamp(value["captured_at"])
        elif version.startswith("daydream.observation."):
            _timestamp(value["valid_at"])
            _timestamp(value["observed_at"])
        if not _VALIDATORS[version].is_valid(value):
            raise ValueError("record")
        if version == RUN_SCHEMA_VERSION:
            _validate_run_evidence(value)
        elif version.startswith("daydream.observation."):
            _validate_observation(value)
        else:
            _timestamp(value["observed_before"])
            if value["valid_before"] is not None:
                _timestamp(value["valid_before"])
            for kind in ("runs", "observations"):
                if len({member["identity"] for member in value[kind]}) != len(value[kind]):
                    raise ValueError("duplicate snapshot members")
        return dict(json.loads(canonical_json(value)))


def _iter_jsonl_documents(raw_bytes: bytes, start: int) -> Iterator[dict[str, Any]]:
    pos = start
    length = len(raw_bytes)
    while pos < length:
        end = raw_bytes.find(b"\n", pos)
        if end < 0:
            raise _InvalidRecord("invalid RunRecord: record")
        line = raw_bytes[pos:end]
        pos = end + 1
        if not line.strip():
            raise _InvalidRecord("invalid RunRecord: record")
        with _invalid("RunRecord"):
            doc = json.loads(line)
            if not isinstance(doc, dict):
                raise ValueError("record")
        yield doc


def _iter_path_documents(
    handle: BinaryIO, *, total_bytes: int, max_record_bytes: int | None,
) -> Generator[dict[str, Any]]:
    try:
        saw_line = False
        while True:
            if max_record_bytes is not None:
                remaining = max_record_bytes - total_bytes
                line = handle.readline(remaining + 1)
                total_bytes += len(line)
                if not line:
                    break
                if total_bytes > max_record_bytes:
                    raise StoreError("record_too_large")
            else:
                line = handle.readline()
                if not line:
                    break
            saw_line = True
            if not line.endswith(b"\n"):
                raise _InvalidRecord("invalid RunRecord: record")
            body = line[:-1]
            if not body.strip():
                raise _InvalidRecord("invalid RunRecord: record")
            with _invalid("RunRecord"):
                doc = json.loads(body)
                if not isinstance(doc, dict):
                    raise ValueError("record")
            yield doc
        if not saw_line:
            raise _InvalidRecord("invalid RunRecord: record")
    finally:
        handle.close()


class _PathDocumentStream:
    """Lazy line-by-line document iterator owning an open file handle."""

    def __init__(self, handle: BinaryIO, *, total_bytes: int, max_record_bytes: int | None) -> None:
        self._handle = handle
        self._iter = _iter_path_documents(handle, total_bytes=total_bytes, max_record_bytes=max_record_bytes)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        return next(self._iter)

    def close(self) -> None:
        try:
            self._iter.close()
        finally:
            self._handle.close()


def _open_run_record_path(path: Path, *, max_record_bytes: int | None) -> tuple[bytes, BinaryIO]:
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise StoreError("unsafe_storage_path")
    if max_record_bytes is not None and metadata.st_size > max_record_bytes:
        raise StoreError("record_too_large")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise StoreError("unsafe_storage_path") from None
        raise
    try:
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    try:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise StoreError("unsafe_storage_path")
        if max_record_bytes is not None and opened.st_size > max_record_bytes:
            raise StoreError("record_too_large")
        if max_record_bytes is not None:
            line1 = handle.readline(max_record_bytes + 1)
            if len(line1) > max_record_bytes:
                raise StoreError("record_too_large")
        else:
            line1 = handle.readline()
    except BaseException:
        handle.close()
        raise
    return line1, handle


def _run_envelope(
    raw: Mapping[str, Any] | str | bytes | os.PathLike[str],
    documents: Iterable[Any] | None = None,
    *,
    max_record_bytes: int | None = None,
) -> tuple[Record, Iterable[Any] | None]:
    """Validate a run record with its trajectory documents split out for streaming.

    ``documents`` supplies them separately for a record whose trajectory value omits
    them. Multi-line JSONL ``str``/``bytes`` and ``os.PathLike`` inputs stream lines
    2..N lazily. The returned envelope holds a unique placeholder where they splice back in.
    """
    if max_record_bytes is not None and max_record_bytes <= 0:
        raise ValueError("max_record_bytes must be positive")
    handle: BinaryIO | None = None
    keep_handle = False
    try:
        if isinstance(raw, os.PathLike):
            line1, handle = _open_run_record_path(Path(os.fspath(raw)), max_record_bytes=max_record_bytes)
            if not line1:
                raise _InvalidRecord("invalid RunRecord: record")
            try:
                with _invalid("RunRecord"):
                    value = json.loads(line1)
            except _InvalidRecord:
                if max_record_bytes is not None:
                    remaining = max_record_bytes - len(line1)
                    rest = handle.read(remaining + 1)
                    if len(line1) + len(rest) > max_record_bytes:
                        raise StoreError("record_too_large") from None
                else:
                    rest = handle.read()
                with _invalid("RunRecord"):
                    value = json.loads(line1 + rest)
            else:
                with _invalid("RunRecord"):
                    if not isinstance(value, dict):
                        raise ValueError("schema_version")
                    section = value.get("trajectories")
                    payload = section.get("value") if isinstance(section, dict) else None
                    can_stream = (
                        documents is None
                        and isinstance(section, dict)
                        and section.get("status") == "available"
                        and isinstance(payload, dict)
                        and "documents" not in payload
                        and line1.endswith(b"\n")
                    )
                    if not can_stream:
                        if handle.read(1):
                            raise ValueError("record")
                    else:
                        documents = _PathDocumentStream(
                            handle, total_bytes=len(line1), max_record_bytes=max_record_bytes,
                        )
                        keep_handle = True
        elif isinstance(raw, (str, bytes)):
            if isinstance(raw, str):
                try:
                    raw_bytes = raw.encode("utf-8")
                except UnicodeError:
                    raise _InvalidRecord("invalid RunRecord: record") from None
            else:
                raw_bytes = raw
            if max_record_bytes is not None and len(raw_bytes) > max_record_bytes:
                raise StoreError("record_too_large")
            with _invalid("RunRecord"):
                nl = raw_bytes.find(b"\n")
                if nl == -1 or nl == len(raw_bytes) - 1:
                    value = json.loads(raw_bytes)
                else:
                    line1 = raw_bytes[:nl]
                    try:
                        value = json.loads(line1)
                    except ValueError:
                        value = json.loads(raw_bytes)
                    else:
                        if not isinstance(value, dict):
                            raise ValueError("schema_version")
                        if documents is not None or not raw_bytes.endswith(b"\n"):
                            raise ValueError("record")
                        section = value.get("trajectories")
                        payload = section.get("value") if isinstance(section, dict) else None
                        if (
                            not isinstance(section, dict)
                            or section.get("status") != "available"
                            or not isinstance(payload, dict)
                            or "documents" in payload
                        ):
                            raise ValueError("record")
                        documents = _iter_jsonl_documents(raw_bytes, nl + 1)
        else:
            with _invalid("RunRecord"):
                value = dict(raw)

        with _invalid("RunRecord"):
            if not isinstance(value, dict):
                raise ValueError("schema_version")
            section = value.get("trajectories")
            payload = section.get("value") if isinstance(section, dict) else None
            if isinstance(section, dict) and isinstance(payload, dict):
                if documents is None and isinstance(payload.get("documents"), list):
                    documents = payload["documents"]
                elif documents is not None and "documents" in payload:
                    raise ValueError("record")
                if documents is not None:
                    # Each document is validated as it streams; the schema sees one stand-in object.
                    value["trajectories"] = {**section, "value": {**payload, "documents": [{}]}}
            elif documents is not None:
                raise ValueError("record")
        envelope = _parse(value, RUN_SCHEMA_VERSION)
        if documents is not None:
            envelope["trajectories"]["value"]["documents"] = f"documents-{uuid4().hex}"
        return envelope, documents
    except BaseException:
        keep_handle = False
        raise
    finally:
        if handle is not None and not keep_handle:
            handle.close()


def _write_run_text(envelope: Record, documents: Iterable[Any] | None, write: Callable[[str], None]) -> None:
    """Write a validated envelope's canonical text, checking and splicing in each streamed document.

    The text equals ``canonical_json`` of the whole record. Validation failures raise the
    value-free ``invalid RunRecord`` error; errors from ``documents`` or ``write`` propagate.
    """
    text = canonical_json(envelope)
    if documents is None:
        write(text)
        return
    trajectories = envelope["trajectories"]["value"]
    checks = _TrajectoryChecks(envelope["run_id"], trajectories["root_trajectory_id"])
    try:
        prefix, suffix = text.split(json.dumps(trajectories["documents"], ensure_ascii=False))
        write(prefix + "[")
        for index, document in enumerate(documents):
            with _invalid("RunRecord"):
                checks.admit(document)
                text = canonical_json(document)
            if index:
                write(",")
            write(text)
            del document, text  # a loop variable would keep this document alive while the next is read
        with _invalid("RunRecord"):
            checks.finish()
        write("]" + suffix)
    finally:
        if isinstance(documents, _PathDocumentStream):
            documents.close()


def _parse_typed(raw: Mapping[str, Any] | str | bytes, *, versions: tuple[str, ...], name: str) -> Record:
    """Decode and version-gate ``raw`` before the full ``_parse`` validation.

    A non-mapping payload and an undecodable one both surface as ``invalid
    <name>: record``; a decoded object whose ``schema_version`` is outside
    ``versions`` surfaces as ``invalid <name>: schema_version``.
    """
    with _invalid(name):
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
        version = value.get("schema_version") if isinstance(value, dict) else None
    if version not in versions:
        raise _InvalidRecord(f"invalid {name}: schema_version")
    return _parse(value, version)


def iter_run_record_documents(
    source: os.PathLike[str] | Mapping[str, Any] | str | bytes,
    *,
    max_record_bytes: int | None = None,
) -> tuple[Record, Iterator[dict[str, Any]] | None]:
    """Validate a run record and stream its trajectory documents lazily."""
    envelope, documents = _run_envelope(source, max_record_bytes=max_record_bytes)
    if documents is None:
        return envelope, None
    return envelope, cast(Iterator[dict[str, Any]], iter(documents))


def parse_run(raw: Mapping[str, Any] | str | bytes | os.PathLike[str]) -> Record:
    envelope, documents = iter_run_record_documents(raw)
    parts: list[str] = []
    _write_run_text(envelope, documents, parts.append)
    return dict(json.loads("".join(parts)))


def parse_observation(raw: Mapping[str, Any] | str | bytes) -> Record:
    return _parse_typed(raw, versions=("daydream.observation.v4",), name="ObservationRecord")


def parse_snapshot(raw: Mapping[str, Any] | str | bytes) -> Record:
    return _parse_typed(raw, versions=("daydream.snapshot.v2",), name="Snapshot")


def validate_record_targets(runs: Sequence[Record], observations: Sequence[Record]) -> None:
    """Validate observation references against a complete collection of typed runs."""
    targets = {run["run_id"]: {item["item_uid"] for item in (run["findings"]["value"] or {}).get("items", [])}
               for run in runs}
    for record in observations:
        items = targets.get(record["run_id"])
        if items is None:
            raise StoreError("unknown_run_reference")
        if record.get("item_uid") is not None and record["item_uid"] not in items:
            raise StoreError("orphan_finding_reference")


def semantic_evidence_digest(value: Any) -> str:
    _JSON.validate_python(value)
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _validate_observation(record: Record) -> None:
    evidence, correction = record["semantic_evidence"], record.get("correction")
    captures = record.get("reply_captures", [])
    contents = ([correction] if correction is not None else []) + captures
    for content in contents:
        if content["status"] == "available":
            if content.get("text") is None or hashlib.sha256(
                content["text"].encode()).hexdigest() != content.get("captured_sha256"):
                raise ValueError("invalid captured correction")
        elif content.get("text") is not None or content.get("captured_sha256") is not None:
            raise ValueError("absent correction contains captured content")
    if len({capture["source_reply_id"] for capture in captures}) != len(captures):
        raise ValueError("duplicate source reply capture")
    if captures and (record["payload"]["type"] != "finding-judgment"
                     or record.get("evidence_digest_scheme") != "reply-evidence-v1"):
        raise ValueError("reply captures require source-bound finding evidence")
    if record.get("evidence_digest_scheme", "canonical-json-v1") == "reply-evidence-v1":
        if not isinstance(evidence, list) or any(not isinstance(reply, dict) for reply in evidence):
            raise ValueError("reply semantic evidence must be a list of objects")
        expected = reply_evidence_digest(evidence)
        for content in contents:
            matching = [reply for reply in evidence if str(reply.get("reply_id", reply.get("id", "")))
                        == content["source_reply_id"]]
            if len(matching) != 1 or matching[0].get("body_sha256") != content.get("body_sha256"):
                raise ValueError("correction conflicts with source evidence")
    else:
        expected = semantic_evidence_digest(evidence)
    if expected != record["evidence_digest"]:
        raise ValueError("semantic evidence digest mismatch")
    if record["payload"]["type"] == "finding-judgment":
        if evidence is None or not record.get("item_uid"):
            raise ValueError("finding judgment requires evidence and an item target")
    elif record.get("item_uid") is not None:
        raise ValueError("run-level observation cannot target a finding")
    if record["role"] in ("rater", "adjudicator") and _MODEL_AUTHOR_RE.search(record["author"]):
        raise ValueError("model author cannot hold a human role")
    if record["role"] == "model-suggested":
        record["review_required"] = True


def _validate_run_evidence(run: Record) -> None:
    """Validate complete raw sections without rewriting producer payloads."""
    task = run['original_task']
    if task['status'] == 'available':
        value = task['value']
        local = 'source_id' in value['analyzed_revision']
        if local != (value['input_scope'] == 'captured_working') or local != value['untracked_files_included']:
            raise ValueError('captured source identity differs from input population policy')
        final = run['final_state']
        if final['status'] == 'available':
            if local != ('source_id' in final['value']) or local and (
                    final['value']['source_id'] != value['analyzed_revision']['source_id']
                    or final['value']['head_sha'] != value['analyzed_revision']['head_sha']):
                raise ValueError('captured final state differs from reviewed source identity')
    for name, text_key, digest_key in (("original_task", "diff", "diff_sha256"),
                                      ("recommended_patch", "patch", "sha256")):
        section = run[name]
        if section["status"] == "available" and section["value"][digest_key] != hashlib.sha256(
            section["value"][text_key].encode()).hexdigest():
            raise ValueError(f"{name} digest does not match captured content")
    if run["trajectories"]["status"] == "available":
        _timestamp(run["trajectories"]["value"]["cutoff_at"])
    if run["findings"]["status"] == "available":
        findings = run["findings"]["value"]
        if len({item["item_uid"] for item in findings["items"]}) != len(findings["items"]):
            raise ValueError("findings contain duplicate identities")
        if any(len(set(item["source_uids"])) != len(item["source_uids"]) for item in findings["items"]):
            raise ValueError("finding source_uids contain duplicate identities")


def portable_evidence_document(raw: bytes, *, trajectory_id: str, session_id: str) -> dict[str, Any]:
    """Embed one evidence document's exact typed JSONL records with their source digest."""
    return {"trajectory_id": trajectory_id, "session_id": session_id,
            "sha256": hashlib.sha256(raw).hexdigest(), "evidence_jsonl": raw.decode("ascii")}


def evidence_document_view(document: Mapping[str, Any]) -> dict[str, Any]:
    """Verify an embedded evidence document against its digest and identity, then reduce it."""
    if set(document) != {"trajectory_id", "session_id", "sha256", "evidence_jsonl"}:
        raise ValueError("evidence document fields are malformed")
    raw = document["evidence_jsonl"].encode("ascii")
    if hashlib.sha256(raw).hexdigest() != document["sha256"]:
        raise ValueError("evidence document bytes differ from their digest")
    view = read_document_view(raw)
    if view["trajectory_id"] != document["trajectory_id"] or view["session_id"] != document["session_id"]:
        raise ValueError("evidence document identity differs from its records")
    return view


class _TrajectoryChecks:
    """Per-document trajectory checks that retain only the facts the run-level checks need."""

    def __init__(self, run_id: str, root_trajectory_id: Any) -> None:
        self.run_id, self.root_trajectory_id = run_id, root_trajectory_id
        self.step_ids: dict[str, set[Any]] = {}
        self.summaries: list[Any] = []
        self._known: dict[str, tuple[dict[str, Any], bool]] = {}

    def admit(self, document: Any) -> None:
        _JSON.validate_python(document)
        view = evidence_document_view(document)
        identity = view.get("trajectory_id")
        if not isinstance(identity, str) or not identity or identity in self.step_ids:
            raise ValueError("trajectory documents need unique identities")
        if view.get("session_id") != self.run_id:
            raise ValueError("trajectory session_id differs from run_id")
        self.step_ids[identity] = {step["step_id"] for step in view["steps"]}
        self.summaries.append((view.get("extra") or {}).get("subtrajectories", []))

    def finish(self) -> None:
        if self.root_trajectory_id != self.run_id or self.run_id not in self.step_ids:
            raise ValueError("trajectory root identity differs from run_id")
        for summaries in self.summaries:
            if not isinstance(summaries, list):
                raise ValueError("trajectory invocation summaries must be an ordered array")
            for summary in summaries:
                if not isinstance(summary, dict):
                    raise ValueError("trajectory invocation summary must be a mapping")
                if "invocation_id" in summary:
                    self._validate_invocation(summary, nested=False)
                elif "trajectory_id" in summary:
                    # A registered fork can fail before producing a document; keep its identity without inventing one.
                    for invocation in summary.get("invocations", []):
                        self._validate_invocation(invocation, nested=True)

    def _validate_invocation(self, invocation: dict[str, Any], *, nested: bool) -> None:
        invocation_id = invocation.get("invocation_id")
        actual = self.step_ids.get(invocation.get("trajectory_id", ""))
        if not isinstance(invocation_id, str) or not invocation_id or actual is None:
            raise ValueError("invocation requires identity and an existing document")
        if not compatible_invocation_summary(self._known.get(invocation_id), (invocation, nested)):
            raise ValueError("invocation identity has conflicting summaries")
        step_ids = invocation.get("step_ids")
        if (not isinstance(step_ids, list) or any(type(step_id) is not int for step_id in step_ids)
                or len(set(step_ids)) != len(step_ids) or not set(step_ids) <= actual):
            raise ValueError("invocation step membership references absent or duplicate steps")
        if not nested or invocation_id not in self._known:
            self._known[invocation_id] = (invocation, nested)


def write_run_record_stream(
    dst: Path | os.PathLike[str],
    envelope: Mapping[str, Any],
    documents: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_record_bytes: int | None = None,
) -> Path:
    """Validate and atomically stream a multi-line ``daydream.run.v6`` JSONL record."""
    if max_record_bytes is not None and max_record_bytes <= 0:
        raise ValueError("max_record_bytes must be positive")
    validated_envelope, resolved_documents = _run_envelope(envelope, documents)
    line1_envelope = dict(validated_envelope)
    if resolved_documents is not None:
        trajectories = dict(line1_envelope["trajectories"])
        payload = dict(trajectories["value"])
        payload.pop("documents", None)
        trajectories["value"] = payload
        line1_envelope["trajectories"] = trajectories
    line1_bytes = (canonical_json(line1_envelope) + "\n").encode("utf-8")
    size = len(line1_bytes)
    if max_record_bytes is not None and size > max_record_bytes:
        raise StoreError("record_too_large")
    dst_path = Path(os.fspath(dst))
    dst_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, raw_tmp = tempfile.mkstemp(dir=dst_path.parent, suffix=".tmp")
    tmp = Path(raw_tmp)
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(line1_bytes)
            if resolved_documents is not None:
                checks = _TrajectoryChecks(
                    line1_envelope["run_id"],
                    line1_envelope["trajectories"]["value"]["root_trajectory_id"],
                )
                for document in resolved_documents:
                    with _invalid("RunRecord"):
                        checks.admit(document)
                        chunk = (canonical_json(document) + "\n").encode("utf-8")
                    size += len(chunk)
                    if max_record_bytes is not None and size > max_record_bytes:
                        raise StoreError("record_too_large")
                    handle.write(chunk)
                    del document, chunk
                with _invalid("RunRecord"):
                    checks.finish()
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        _publish_staged(dst_path, tmp, dir_fsync=True, mode=0o600)
        return dst_path
    finally:
        tmp.unlink(missing_ok=True)


def _fork_filename(trajectory_id: str, run_id: str) -> str:
    raw = trajectory_id.removeprefix(f"{run_id}:")
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")[:80].rstrip("-")
    if not slug:
        slug = "fork"
    digest = hashlib.sha256(trajectory_id.encode("utf-8")).hexdigest()[:16]
    return f"{slug}--{digest}{DOCUMENT_SUFFIX}"


def _write_exclusive_private_file(target: Path, data: bytes) -> None:
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        handle = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(data)
        handle.flush()
        os.fchmod(handle.fileno(), 0o600)
        os.fsync(handle.fileno())


def materialize_run_directory(
    source: os.PathLike[str] | Mapping[str, Any] | str | bytes,
    out_dir: Path | os.PathLike[str],
    *,
    max_record_bytes: int | None = None,
) -> Path:
    """Materialize a run record's verified evidence documents into ``out_dir``."""
    dest = Path(os.fspath(out_dir)).expanduser().absolute()
    try:
        projection_path(dest)
        if dest.parent == dest:
            raise ArtifactVisibilityError("materialization destination must have a parent directory")
        for index, component in enumerate((dest, *dest.parents)):
            try:
                metadata = component.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ArtifactVisibilityError("materialization destination could not be inspected") from exc
            if stat.S_ISLNK(metadata.st_mode):
                raise ArtifactVisibilityError("materialization destination ancestry contains a symlink")
            if index > 0 and not stat.S_ISDIR(metadata.st_mode):
                raise ArtifactVisibilityError("materialization destination ancestry is not a directory")
    except ArtifactVisibilityError:
        raise StoreError("unsafe_storage_path") from None

    try:
        dest_meta = dest.lstat()
    except FileNotFoundError:
        dest_meta = None
    if dest_meta is not None:
        if not stat.S_ISDIR(dest_meta.st_mode) or any(dest.iterdir()):
            raise ValueError("materialization destination is not empty")

    if not dest.parent.exists():
        try:
            create_private_directory(dest.parent)
        except ArtifactVisibilityError:
            raise StoreError("unsafe_storage_path") from None

    documents: Iterator[dict[str, Any]] | None = None
    stage_dir: Path | None = None
    try:
        envelope, documents = iter_run_record_documents(source, max_record_bytes=max_record_bytes)
        if documents is None:
            raise ValueError("run record has no trajectory documents")

        stage_dir = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.tmp-"))
        os.chmod(stage_dir, 0o700)
        run_id = envelope["run_id"]
        checks = _TrajectoryChecks(run_id, envelope["trajectories"]["value"]["root_trajectory_id"])
        forks_dir = siblings_directory(stage_dir)
        wrote_fork = False
        for doc in documents:
            with _invalid("RunRecord"):
                checks.admit(doc)
            raw = doc["evidence_jsonl"].encode("ascii")
            if doc["trajectory_id"] == run_id:
                target = run_document_path(stage_dir)
            else:
                if not wrote_fork:
                    forks_dir.mkdir(mode=0o700, exist_ok=True)
                    os.chmod(forks_dir, 0o700)
                    wrote_fork = True
                target = sibling_document_path(stage_dir, _fork_filename(doc["trajectory_id"], run_id))
            _write_exclusive_private_file(target, raw)
            del doc, raw
        with _invalid("RunRecord"):
            checks.finish()
        if wrote_fork:
            _fsync_directory(forks_dir)
        _fsync_directory(stage_dir)

        try:
            current = dest.lstat()
        except FileNotFoundError:
            current = None
        if current is not None:
            if stat.S_ISLNK(current.st_mode):
                raise StoreError("unsafe_storage_path")
            if not stat.S_ISDIR(current.st_mode):
                raise ValueError("materialization destination is not empty")
            try:
                dest.rmdir()
            except OSError:
                raise ValueError("materialization destination is not empty") from None
        os.replace(stage_dir, dest)
        os.chmod(dest, 0o700)
        _fsync_directory(dest.parent)
        return dest
    finally:
        if isinstance(documents, _PathDocumentStream):
            documents.close()
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


_DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_RECORD_NAME = re.compile(r"[0-9a-f]{64}\.jsonl")
_DIRECTORIES = ("runs", "observations", "snapshots")


@dataclass(frozen=True)
class CommitResult:
    identity: str
    digest: str
    committed: bool
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class SnapshotRecords:
    snapshot: Record
    runs: tuple[Record, ...]
    observations: tuple[Record, ...]
    eligible_observations: tuple[Record, ...]
    diagnostics: tuple[str, ...] = ()

    def effective_judgment(self, run_id: str, item_uid: str) -> dict[str, Any]:
        """Resolve eligible finding history with the unchanged precedence reducer."""
        history = [{**record, **record["payload"], "record_id": item_uid, "labeler": record["author"],
                    "evidence": record["semantic_evidence"]} for record in self.eligible_observations
                   if record["run_id"] == run_id and record.get("item_uid") == item_uid
                   and record["payload"]["type"] == "finding-judgment"]
        if not history:
            raise StoreError("missing_eligible_finding_judgment")
        return effective_adjudication(history)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def record_name(identity: str) -> str:
    """The file name that holds the record with ``identity`` in its kind's store directory."""
    return _sha(identity.encode()) + ".jsonl"


# Recovery removes a stage only once it is unlocked and untouched this long. Some filesystems
# grant a held lock to another descriptor: on Docker Desktop's macOS bind mounts (virtiofs
# "fakeowner"), descriptors in one container can share a lock, so a live writer's stage
# looked abandoned and recovery deleted it before publish (#1883).
_STAGE_GRACE_SECONDS = 3600


def _abandoned(staged: Path) -> bool:
    """Whether a staged temp is still linked, unlocked, and untouched for the grace period."""
    try:
        handle = open(staged, "rb")
    except FileNotFoundError:
        return False
    with handle:
        if time.time() - os.fstat(handle.fileno()).st_mtime <= _STAGE_GRACE_SECONDS:
            return False
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return os.fstat(handle.fileno()).st_nlink > 0


class LocalRecordStore:
    """Persist validated new records and read explicitly selected snapshots."""
    def __init__(self, root: Path, *, max_record_bytes: int = _DEFAULT_MAX_RECORD_BYTES) -> None:
        if max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be positive")
        self.root = Path(root).expanduser().absolute()
        self.max_record_bytes = max_record_bytes

    def commit_run(
        self,
        record: Mapping[str, Any] | str | bytes | os.PathLike[str],
        documents: Iterable[Mapping[str, Any]] | None = None,
    ) -> CommitResult:
        """Commit one immutable run; an identical retry is a no-op.

        ``documents`` streams the trajectory documents of a record whose trajectory value
        omits them. Either way, each document is validated and staged as it streams, outside
        the store lock; an ``OSError`` while staging reports ``persistence_failed``.
        """
        self._check_size(record)
        try:
            envelope, resolved_documents = _run_envelope(record, documents, max_record_bytes=self.max_record_bytes)
        except _REJECTED:
            raise StoreError("invalid_or_unknown_record_schema") from None
        except OSError:
            raise StoreError("persistence_failed") from None
        return self._commit_run(envelope, resolved_documents)

    def append_observation(self, record: Mapping[str, Any] | str | bytes) -> CommitResult:
        """Append history without overwriting prior decisions or source evidence."""
        parsed = self._parse(record, run=False)
        return self._commit_observation(parsed, parsed["observation_id"])

    def read_records(self) -> dict[str, tuple[Record, ...]]:
        """Read all validated current history without applying a temporal cutoff."""
        with self._locked():
            runs = tuple(record for _member, record in self._members("runs"))
            observations = tuple(record for _member, record in self._members("observations"))
            for record in observations:
                self._validate_target(record)
            return {"runs": runs, "observations": observations}

    def record_index(self) -> dict[str, list[str]]:
        """List each kind's record file names in name order without reading them.

        A listed name is fully published and never changes, so the lock is released on return.
        """
        with self._locked():
            return {kind: self._published(kind) for kind in ("runs", "observations")}

    def read_record(self, kind: str, name: str) -> tuple[bytes, Record]:
        """Read one listed record file's exact bytes and fully validated record outside the lock."""
        if kind not in ("runs", "observations") or not _RECORD_NAME.fullmatch(name):
            raise StoreError("unknown_shard")
        try:
            return self._checked(kind, self.root / kind / name)
        except OSError:
            raise StoreError("persistence_failed") from None

    def record_download_source(
        self, source: Mapping[str, Any], *, runs: Sequence[Record], observations: Sequence[Record],
    ) -> None:
        """Persist download provenance only while exact validated membership still matches."""
        with self._locked():
            current = {kind: tuple(record for _member, record in self._members(kind))
                       for kind in ("runs", "observations")}
            validate_record_targets(current["runs"], current["observations"])
            for kind, expected in (("runs", runs), ("observations", observations)):
                identity = "run_id" if kind == "runs" else "observation_id"
                if {record[identity]: record for record in current[kind]} != {
                    record[identity]: record for record in expected
                }:
                    raise StoreError("download_destination_conflict")
            path = self.root / "source.json"
            if path.is_symlink() or (path.exists() and not stat.S_ISREG(path.lstat().st_mode)):
                raise StoreError("unsafe_storage_path")
            self._atomic_write(path, self._payload(dict(source)))

    def _download_source(self) -> Record | None:
        path = self.root / "source.json"
        if not path.exists() and not path.is_symlink():
            return None
        try:
            value = json.loads(self._read_bytes(path))
            if (not isinstance(value, dict) or not isinstance(value.get("repository"), str)
                    or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*",
                                        value["repository"])
                    or not isinstance(value.get("revision"), str)
                    or not re.fullmatch(r"[a-f0-9]{40}", value["revision"])
                    or value.get("manifest_sha256") is not None and (
                        not isinstance(value["manifest_sha256"], str)
                        or not _DIGEST.fullmatch(value["manifest_sha256"]))):
                raise ValueError
            return value
        except (ValueError, UnicodeError, RecursionError):
            raise StoreError("invalid_download_source") from None

    def _check_size(self, value: Any) -> None:
        if isinstance(value, str):
            try:
                size = len(value.encode("utf-8"))
            except UnicodeError:
                raise StoreError("invalid_or_unknown_record_schema") from None
        elif isinstance(value, bytes):
            size = len(value)
        else:
            size = 0
        if size > self.max_record_bytes:
            raise StoreError("record_too_large")

    def _parse(self, value: Any, *, run: bool) -> Record:
        self._check_size(value)
        try:
            return parse_run(value) if run else parse_observation(value)
        except _REJECTED:
            raise StoreError("invalid_or_unknown_record_schema") from None

    def _payload(self, record: Record) -> bytes:
        text = canonical_json(record)
        data = (text + "\n").encode("utf-8")
        if len(data) > self.max_record_bytes:
            raise StoreError("record_too_large")
        return data

    @contextmanager
    def _locked(self) -> Iterator[tuple[str, ...]]:
        try:
            for path in (self.root, *(self.root / name for name in _DIRECTORIES)):
                create_private_directory(projection_path(path))
            descriptor = os.open(self.root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "rb") as lock:
                os.fchmod(lock.fileno(), 0o600)
                fcntl.flock(lock, fcntl.LOCK_EX)
                diagnostics: list[str] = []
                for staged in (path for name in _DIRECTORIES for path in (self.root / name).glob("*.tmp")):
                    try:
                        metadata = staged.lstat()
                    except FileNotFoundError:
                        continue
                    if not stat.S_ISREG(metadata.st_mode):
                        raise StoreError("unsafe_storage_path")
                    if _abandoned(staged):
                        staged.unlink(missing_ok=True)
                        diagnostics.append("recovered_interrupted_write")
                yield tuple(diagnostics)
        except ArtifactVisibilityError:
            raise StoreError("unsafe_storage_path") from None
        except OSError:
            raise StoreError("persistence_failed") from None

    def _atomic_write(self, path: Path, data: bytes) -> None:
        if len(data) > self.max_record_bytes:
            raise StoreError("record_too_large")
        try:
            atomic_write_bytes(path, data, fsync=True, dir_fsync=True, mode=0o600)
        except OSError:
            path.unlink(missing_ok=True)
            raise

    def _read_bytes(self, path: Path) -> bytes:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise StoreError("unsafe_storage_path")
        if metadata.st_size > self.max_record_bytes:
            raise StoreError("record_too_large")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            data = handle.read(min(os.fstat(handle.fileno()).st_size, self.max_record_bytes) + 1)
        if len(data) > self.max_record_bytes:
            raise StoreError("record_too_large")
        if not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise StoreError("malformed_or_interrupted_record")
        return data

    def _shard(self, kind: str, identity: str) -> Path:
        return self.root / kind / record_name(identity)

    def _commit_run(self, envelope: Record, documents: Iterable[Any] | None) -> CommitResult:
        """Stage one run record outside the store lock, then compare or publish it under the lock.

        The stage is a ``*.tmp`` file created under the lock and locked by its writer until
        it is published or removed, and recovery also skips any stage written within the last
        hour, so interrupted-write recovery skips it while the writer lives even where the
        filesystem doesn't keep the lock exclusive.
        """
        identity = envelope["run_id"]
        path = self._shard("runs", identity)
        try:
            with self._locked() as recovered:
                stage = tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False)
                fcntl.flock(stage, fcntl.LOCK_EX)
            staged = Path(stage.name)
            digest = hashlib.sha256()
            size = 0

            def write(text: str) -> None:
                nonlocal size
                chunk = text.encode("utf-8")
                size += len(chunk)
                if size >= self.max_record_bytes:  # the trailing newline must still fit
                    raise StoreError("record_too_large")
                digest.update(chunk)
                stage.write(chunk)

            with stage:
                try:
                    try:
                        _write_run_text(envelope, documents, write)
                        stage.write(b"\n")
                        stage.flush()
                        os.fsync(stage.fileno())
                    except _REJECTED:
                        raise StoreError("invalid_or_unknown_record_schema") from None
                    except OSError:
                        raise StoreError("persistence_failed") from None
                    recorded = digest.copy()
                    recorded.update(b"\n")
                    with self._locked() as also_recovered:
                        diagnostics = recovered + also_recovered
                        if path.exists():
                            if not self._holds(path, size + 1, recorded.hexdigest()):
                                raise StoreError("immutable_identity_conflict")
                            return CommitResult(identity, digest.hexdigest(), False, diagnostics)
                        try:
                            _publish_staged(path, staged, dir_fsync=True, mode=0o600)
                        except OSError:
                            path.unlink(missing_ok=True)
                            raise
                        return CommitResult(identity, digest.hexdigest(), True, diagnostics)
                finally:
                    staged.unlink(missing_ok=True)  # before closing the stage releases its lock
        finally:
            if isinstance(documents, _PathDocumentStream):
                documents.close()

    @staticmethod
    def _holds(path: Path, size: int, sha256: str) -> bool:
        """Whether the shard at *path* holds exactly *size* bytes with this SHA-256, read in chunks."""
        if not stat.S_ISREG(path.lstat().st_mode):
            raise StoreError("unsafe_storage_path")
        with open(path, "rb") as shard:
            return (os.fstat(shard.fileno()).st_size == size
                    and hashlib.file_digest(shard, "sha256").hexdigest() == sha256)

    def _commit_observation(self, record: Record, identity: str) -> CommitResult:
        data = self._payload(record)
        digest = _sha(data[:-1])
        with self._locked() as diagnostics:
            path = self._shard("observations", identity)
            if path.exists():
                previous = self._read_bytes(path)
                self._parse(previous, run=False)
                if previous == data:
                    return CommitResult(identity, digest, False, diagnostics)
                raise StoreError("immutable_identity_conflict")
            self._validate_target(record)
            self._atomic_write(path, data)
            return CommitResult(identity, digest, True, diagnostics)

    def _validate_target(self, record: Record) -> None:
        path = self._shard("runs", record["run_id"])
        if not path.exists():
            raise StoreError("unknown_run_reference")
        validate_record_targets((self._load("runs", path)[1],), (record,))

    def _checked(self, kind: str, path: Path, expected: Record | None = None) -> tuple[bytes, Record]:
        if not _RECORD_NAME.fullmatch(path.name):
            raise StoreError("unknown_shard")
        data = self._read_bytes(path)
        if expected is not None and (
            _sha(data) != expected["shard_digest"] or _sha(data[:-1]) != expected["record_digest"]
        ):
            raise StoreError("snapshot_record_digest_mismatch")
        record = self._parse(data, run=kind == "runs")
        identity = record["run_id" if kind == "runs" else "observation_id"]
        if path.name != record_name(identity) or (expected is not None and identity != expected["identity"]):
            raise StoreError("conflicting_record_identity")
        if self._payload(record) != data:
            raise StoreError("noncanonical_record")
        return data, record

    def _load(
        self, kind: str, path: Path, expected: Record | None = None,
    ) -> tuple[Record, Record]:
        data, record = self._checked(kind, path, expected)
        member = {"identity": record["run_id" if kind == "runs" else "observation_id"],
                  "record_digest": _sha(data[:-1]), "shard": path.name, "shard_digest": _sha(data)}
        return member, record

    def _published(self, kind: str) -> list[str]:
        # Called under the lock after recovery. A remaining stage is a live writer's or one
        # recovery hasn't reclaimed yet (younger than _STAGE_GRACE_SECONDS); never a record.
        names = []
        for path in sorted((self.root / kind).iterdir()):
            if path.suffix == ".tmp":
                continue
            if not _RECORD_NAME.fullmatch(path.name):
                raise StoreError("unknown_shard")
            if not stat.S_ISREG(path.lstat().st_mode):
                raise StoreError("unsafe_storage_path")
            names.append(path.name)
        return names

    def _members(self, kind: str) -> list[tuple[Record, Record]]:
        return [self._load(kind, self.root / kind / name) for name in self._published(kind)]

    def select_snapshot(
        self, *, observed_before: str, valid_before: str | None = None,
    ) -> Record:
        """Pin observe-time membership; valid-time only controls eligible evidence."""
        observed_cutoff = _timestamp(observed_before)
        if valid_before is not None:
            _timestamp(valid_before)
        with self._locked() as diagnostics:
            runs = tuple(member for member, record in self._members("runs") if
                         _timestamp(record["captured_at"]) <= observed_cutoff)
            selected = {member["identity"] for member in runs}
            all_observations = self._members("observations")
            for _member, record in all_observations:
                self._validate_target(record)
            observations = tuple(member for member, record in all_observations if
                                 record["run_id"] in selected and _timestamp(record["observed_at"]) <= observed_cutoff)
            source = self._download_source()
            frozen_source = None if source is None else {
                "repository": source["repository"], "revision": source["revision"],
                "manifest_sha256": source.get("manifest_sha256")}
            value = {"schema_version": "daydream.snapshot.v2", "observed_before": observed_before,
                     "valid_before": valid_before, "runs": list(runs),
                     "observations": list(observations), "source": frozen_source}
            snapshot_id = _sha(canonical_json(value).encode())
            document = parse_snapshot({"snapshot_id": snapshot_id, **value})
            data = (canonical_json(document) + "\n").encode()
            path = self.root / "snapshots" / (snapshot_id + ".jsonl")
            if path.exists():
                if self._read_bytes(path) != data:
                    raise StoreError("snapshot_content_conflict")
            else:
                self._atomic_write(path, data)
            return {**document, "diagnostics": diagnostics}

    def read_snapshot(self, snapshot_id: str) -> SnapshotRecords:
        """Read only the immutable shards pinned by a saved snapshot."""
        raw_id: object = snapshot_id
        if not isinstance(raw_id, str) or not _DIGEST.fullmatch(raw_id):
            raise StoreError("invalid_snapshot_identity")
        with self._locked() as diagnostics:
            path = self.root / "snapshots" / (snapshot_id + ".jsonl")
            if not path.exists():
                raise StoreError("unknown_snapshot")
            try:
                value = json.loads(self._read_bytes(path))
                if not isinstance(value, dict) or "diagnostics" in value:
                    raise StoreError("malformed_snapshot")
                expected_id = value.pop("snapshot_id")
                if expected_id != snapshot_id or _sha(canonical_json(value).encode()) != snapshot_id:
                    raise StoreError("snapshot_digest_mismatch")
                if value["schema_version"] != "daydream.snapshot.v2":
                    raise StoreError("unknown_snapshot_schema")
                pinned = parse_snapshot({"snapshot_id": snapshot_id, **value})
            except (TypeError, KeyError, ValueError, RecursionError) as error:
                if isinstance(error, StoreError):
                    raise
                raise StoreError("malformed_snapshot") from None
            typed_runs = tuple(self._load("runs", self.root / "runs" / member["shard"], member)[1]
                               for member in pinned["runs"])
            typed_observations = tuple(
                self._load("observations", self.root / "observations" / member["shard"], member)[1]
                for member in pinned["observations"])
            selected_runs = {run["run_id"]: run for run in typed_runs}
            cutoff = _timestamp(pinned["observed_before"])
            if any(_timestamp(run["captured_at"]) > cutoff for run in typed_runs):
                raise StoreError("snapshot_temporal_membership_conflict")
            for record in typed_observations:
                if _timestamp(record["observed_at"]) > cutoff:
                    raise StoreError("snapshot_temporal_membership_conflict")
                if record["run_id"] not in selected_runs:
                    raise StoreError("orphan_snapshot_observation")
                validate_record_targets((selected_runs[record["run_id"]],), (record,))
            valid_cutoff = _timestamp(pinned["valid_before"]) if pinned["valid_before"] else None
            eligible = tuple(record for record in typed_observations
                             if valid_cutoff is None or _timestamp(record["valid_at"]) <= valid_cutoff)
            return SnapshotRecords({**pinned, "diagnostics": diagnostics},
                                   typed_runs, typed_observations, eligible, diagnostics)
