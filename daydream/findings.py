"""Strict findings handoff from unprivileged analysis to privileged posting.

Artifacts carry raw finding fields and placement, never rendered comments. The
poster validates size, schema and event identity, reconciles prior bot comments and
publishes without PR checkout access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jsonschema

from daydream.git.models import RepoId
from daydream.immutable_review import IMMUTABLE_REVIEW_INPUT_SCHEMA, validate_immutable_input
from daydream.json_utils import atomic_write_bytes, validate_json_schema
from daydream.output_schema import strict_object
from daydream.review_budget import ReasonCode
from daydream.review_publish.models import (
    FindingPlacement,
    InlineComment,
    PRInfo,
    ReviewFinding,
    placement_entry,
    placement_from_entry,
)
from daydream.review_publish.placement import place_findings
from daydream.review_reporting import REVIEW_CONTEXT_SCHEMA
from daydream.review_result import (
    RUN_TARGET_DECISIONS_MAX_BYTES,
    TERMINAL_RESULT_SCHEMA,
    published_attribution_bytes,
    validate_terminal_result,
)

if TYPE_CHECKING:

    from daydream.git.repo import GitRepo

FINDINGS_SCHEMA_VERSION = 6
IMMUTABLE_FINDINGS_SCHEMA_VERSION = 7

MAX_ARTIFACT_BYTES = 1_048_576
MAX_RAW_ARTIFACT_BYTES = MAX_ARTIFACT_BYTES + RUN_TARGET_DECISIONS_MAX_BYTES


def _enforce_max_artifact_bytes(size: int, limit: int = MAX_ARTIFACT_BYTES) -> None:
    if size > limit:
        raise FindingsValidationError(
            f"artifact size check failed: {size} bytes exceeds the {limit}-byte cap"
        )

_FINDING_PROPERTIES = {
    'fingerprint': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
    **{name: {'type': 'string'} for name in ('path', 'title', 'body')},
    'line': {'type': ['integer', 'null']}, 'placement': {'enum': ['inline', 'file', 'body']},
    **{name: {'type': ['string', 'null']} for name in ('severity', 'confidence')},
}
FINDINGS_SCHEMA: dict[str, Any] = strict_object({
    'schema_version': {'const': FINDINGS_SCHEMA_VERSION}, 'repo': {'type': 'string'},
    'pr_number': {'type': 'integer'}, 'head_sha': {'type': 'string'}, 'kind': {'enum': ['review', 'diagram']},
    'run_info': {'type': ['string', 'null']},
    'review_warnings': {'type': 'array', 'items': {'type': 'string'}},
    'diagrams': {'type': ['object', 'null']},
    'findings': {'type': 'array', 'items': strict_object(_FINDING_PROPERTIES)},
    'terminal_result': TERMINAL_RESULT_SCHEMA,
    'review_context': REVIEW_CONTEXT_SCHEMA,
})
FINDINGS_SCHEMA['required'].remove('terminal_result')
FINDINGS_SCHEMA['required'].remove('review_context')
FINDINGS_SCHEMA['allOf'] = [{
    'if': {'properties': {'kind': {'const': 'review'}}},
    'then': {'required': ['terminal_result']},
    'else': {'not': {'required': ['terminal_result']}, 'properties': {'findings': {'maxItems': 0}}},
}]
IMMUTABLE_FINDINGS_SCHEMA = copy.deepcopy(FINDINGS_SCHEMA)
IMMUTABLE_FINDINGS_SCHEMA['properties'].update({
    'schema_version': {'const': IMMUTABLE_FINDINGS_SCHEMA_VERSION},
    'kind': {'const': 'review'},
    'immutable_input': IMMUTABLE_REVIEW_INPUT_SCHEMA,
})
IMMUTABLE_FINDINGS_SCHEMA['required'].append('immutable_input')


def _validate_immutable_binding(data: dict[str, Any]) -> None:
    """Keep captured PR provenance distinct from the locally analyzed revision."""
    immutable = data['immutable_input']
    validate_immutable_input(immutable)
    provenance, materialization = immutable['provenance'], immutable['materialization']
    for outer, captured in (('repo', 'repository'), ('pr_number', 'pr_number'), ('head_sha', 'head_sha')):
        if data[outer] != provenance[captured]:
            raise ValueError(f'findings {outer} differs from captured provenance')
    revision = data['terminal_result']['analyzed_revision']
    for analyzed, local in (('head_sha', 'head_sha'), ('merge_base_sha', 'comparison_base_sha'),
                            ('diff_key', 'review_diff_key')):
        if revision[analyzed] != materialization[local]:
            raise ValueError(f'findings analyzed {analyzed} differs from immutable materialization')


def _validate_artifact(data: Any) -> None:
    """Validate the current kind-specific envelope and its coverage semantics."""
    version = data.get("schema_version") if isinstance(data, dict) else None
    if type(version) is not int or version not in (FINDINGS_SCHEMA_VERSION, IMMUTABLE_FINDINGS_SCHEMA_VERSION):
        raise FindingsValidationError(f"artifact failed schema validation: unsupported schema version {version!r}")
    try:
        validate_json_schema(data, IMMUTABLE_FINDINGS_SCHEMA if version == IMMUTABLE_FINDINGS_SCHEMA_VERSION
                            else FINDINGS_SCHEMA)
        if data["kind"] == "review":
            if {'source_id', 'tracked_worktree_edits'} & data['terminal_result']['analyzed_revision'].keys():
                raise ValueError('working-tree findings cannot be relabeled as a committed PR artifact')
            immutable = version == IMMUTABLE_FINDINGS_SCHEMA_VERSION
            if immutable:
                _validate_immutable_binding(data)
            validate_terminal_result(data["terminal_result"],
                                     expected_head_sha=None if immutable else data["head_sha"])
            if not data["terminal_result"]["projection_valid"] and data["findings"]:
                raise ValueError("untrustworthy projection must not contain findings")
            if 'review_context' in data:
                terminal = data['terminal_result']
                planned = {scope['scope_id'] for scope in terminal['planned_scopes']}
                entries = data['review_context']['scopes']
                if len({entry['scope_id'] for entry in entries}) != len(entries):
                    raise ValueError('duplicate report scope identities')
                for entry in entries:
                    missing_source = entry['analyzed_revision'] is None and entry['originating_run_id'] is None
                    if entry['scope_id'] not in planned or (
                        not missing_source and entry['analyzed_revision'] != terminal['analyzed_revision']
                    ):
                        raise ValueError('report context differs from terminal snapshot inventory')

    except (jsonschema.ValidationError, ValueError) as exc:
        message = exc.message if isinstance(exc, jsonschema.ValidationError) else str(exc)
        raise FindingsValidationError(f"artifact failed schema validation: {message}") from exc


class FindingsValidationError(Exception):
    """Artifact read/write size, parse, schema or event-binding validation failed."""


@dataclass
class FindingsArtifact:
    """Event-bound findings and optional diagrams for the privileged poster.

    review_warnings block approval/stale resolution but permit surviving findings.
    Diagram payloads omit stored Mermaid;
    the poster validates and renders their final specs.
    """

    repo: str
    pr_number: int
    head_sha: str
    run_info: str | None
    findings: tuple[FindingPlacement, ...]
    kind: str = "review"
    diagrams: dict[str, Any] | None = None
    review_warnings: tuple[str, ...] = ()
    schema_version: int = FINDINGS_SCHEMA_VERSION
    terminal_result: dict[str, Any] | None = None
    review_context: dict[str, Any] | None = None
    immutable_input: dict[str, Any] | None = None

    @property
    def analysis_complete(self) -> bool:
        """Only explicit validated code review evidence establishes completeness."""
        return self.terminal_result is not None and self.terminal_result["analysis_state"] == "complete"

    @property
    def coverage_notice(self) -> tuple[str, ...]:
        """Render typed incomplete/failed coverage for review notices."""
        if self.terminal_result is None or self.analysis_complete:
            return ()
        state = self.terminal_result["analysis_state"]
        reasons = ", ".join(self.terminal_result["reason_codes"])
        return (f"Review analysis is {state}; required coverage was not completed ({reasons}).",)


def build_findings_artifact(
    git: GitRepo,
    pr: PRInfo,
    findings: Sequence[ReviewFinding],
    *,
    run_info: str | None,
    review_warnings: tuple[str, ...] = (),
    kind: str = "review",
    diagrams: dict[str, Any] | None = None,
    review_context: dict[str, Any] | None = None,
    terminal_result: dict[str, Any] | None = None,
    snapshot_diff: str | None = None,
    frozen_only: bool = False,
    immutable_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Place findings against the captured diff in ``git`` and produce the handoff artifact.

    Inline findings retain their posted lines; file/body findings have line=None. Diagram-only
    callers provide no findings. Immutable callers pass the prepared source's repository and the
    validated input; placement reads its local commits while the envelope keeps the captured identity.
    """
    if (kind == 'review') != (terminal_result is not None):
        raise FindingsValidationError('review requires terminal_result; diagram forbids code coverage')
    if kind == 'review' and snapshot_diff is None:
        raise FindingsValidationError('review requires the captured snapshot diff')
    if frozen_only and (terminal_result is None or snapshot_diff is None
            or hashlib.sha256(snapshot_diff.encode()).hexdigest() != terminal_result['analyzed_revision']['diff_key']):
        raise FindingsValidationError('frozen findings placement requires the bound snapshot diff')
    artifact: dict[str, Any] = {
        "schema_version": IMMUTABLE_FINDINGS_SCHEMA_VERSION if immutable_input is not None else FINDINGS_SCHEMA_VERSION,
        "repo": pr.slug, "pr_number": pr.number, "head_sha": pr.head_sha, "run_info": run_info, "kind": kind,
        "diagrams": diagrams, "findings": [], "review_warnings": list(review_warnings),
        **({"terminal_result": copy.deepcopy(terminal_result)} if terminal_result is not None else {}),
        **({"review_context": copy.deepcopy(review_context)} if review_context is not None else {}),
        **({"immutable_input": copy.deepcopy(immutable_input)} if immutable_input is not None else {}),
    }
    head_sha = pr.head_sha
    if immutable_input is not None:
        _validate_artifact(artifact)
        head_sha = immutable_input['materialization']['head_sha']
    placements = place_findings(git, head_sha, findings, diff=snapshot_diff or "", frozen_only=frozen_only)
    artifact['findings'] = [placement_entry(placement) for placement in _ordered(placements)]
    return artifact


def _ordered(placements: Sequence[FindingPlacement]) -> list[FindingPlacement]:
    """Inline, then file, then body placements, each in finding order."""
    return sorted(placements, key=lambda placement: ("inline", "file", "body").index(placement.kind))


def committed_finding_item(finding: dict[str, Any]) -> dict[str, Any]:
    """Project one confirmed committed claim onto a canonical item, inventing no confidence or lens."""
    semantic = finding['payload']
    rationale = '\n\n'.join([semantic['claim'], *(
        f'**{label}:** {semantic[key]}'
        for key, label in (('trigger', 'Trigger'), ('consequence', 'Consequence'),
                           ('grounds', 'Supporting grounds'))
    )])
    return {
        'id': finding['id'], 'uid': finding['uid'], 'item_uid': finding['item_uid'],
        'source_uids': list(finding['source_uids']), 'file': semantic['file'], 'line': semantic['line'],
        'description': finding['title'], 'rationale': rationale, 'severity': semantic['severity'],
    }


def build_committed_findings_artifact(
    git: GitRepo, payload: dict[str, Any], *, snapshot_diff: str,
) -> dict[str, Any]:
    """Project a sealed immutable review through placement in the prepared source ``git``.

    Unresolved concerns and native diagnostics remain in the paired committed result;
    this handoff retains confirmed findings and typed coverage.
    """
    from daydream.committed_review_model import RESULT_VERSIONS, validate_committed_result

    validate_committed_result(payload)
    if payload['schema_version'] != RESULT_VERSIONS['immutable']:
        raise FindingsValidationError('committed findings require an immutable result')
    if hashlib.sha256(snapshot_diff.encode()).hexdigest() != payload['analyzed_revision']['diff_key']:
        raise FindingsValidationError('committed findings differ from the captured review diff')
    immutable = payload['immutable_input']
    original = immutable['provenance']
    repo = RepoId.require(original['repository'])
    pr = PRInfo(original['pr_number'], original['head_sha'], original['comparison_base_sha'],
                '', '', repo.owner, repo.name, '')
    return build_findings_artifact(
        git, pr, _committed_findings(payload), run_info=f"Committed review {payload['run_id']}",
        terminal_result=payload['terminal_result'], snapshot_diff=snapshot_diff, immutable_input=immutable,
    )


def _committed_findings(payload: Mapping[str, Any]) -> list[ReviewFinding]:
    """Confirmed claims as findings; placement reads head lines, so an old-side-only location carries none."""
    from daydream.committed_review_model import fragment_spans, head_line

    spans = fragment_spans(payload['assignments'])
    findings = []
    for claim in payload['findings']:
        finding = ReviewFinding.from_item({**committed_finding_item(claim), 'line': head_line(claim, spans)})
        assert finding is not None, 'committed claims always cite a file'
        findings.append(finding.model_copy(update={'source_uids': tuple(claim['source_uids']) or (claim['uid'],)}))
    return findings


def classify_committed_findings(
    git: GitRepo, payload: Mapping[str, Any], *, snapshot_diff: str,
) -> list[dict[str, Any]]:
    """Project confirmed committed findings onto placed canonical items in ``git``'s analyzed head."""
    placements = place_findings(git, payload["analyzed_revision"]["head_sha"], _committed_findings(payload),
                                diff=snapshot_diff)
    return [{"item_uid": placement.finding.item_uid, "source_uids": list(placement.finding.source_uids),
             **placement_entry(placement)} for placement in _ordered(placements)]


def committed_export_bytes(coverage: dict[str, Any], immutable_input: dict[str, Any] | None,
                           claims: list[dict[str, Any]]) -> int:
    """Counted bytes of a committed review's findings export if every claim became a finding.

    An upper bound: each claim is an inline finding relocated to a ten-digit line, and every scope and phase of
    ``coverage`` (unsealed, without target decisions, which the bound does not count) ends incomplete
    with every reason code.
    """
    reasons = sorted(ReasonCode)
    scopes = [outcome['scope_id'] for outcome in coverage['stack_outcomes']]
    terminal = {
        **{key: value for key, value in coverage.items() if key != 'diagnostics'},
        **{key: [{**outcome, 'status': 'incomplete', 'reason_codes': reasons} for outcome in coverage[key]]
           for key in ('stack_outcomes', 'phase_outcomes')},
        'pipeline_state': 'cancelled', 'projection_valid': False, 'completed_stacks': [], 'failed_stacks': scopes,
        'uncovered_stacks': scopes, 'analysis_state': 'incomplete', 'reason_codes': reasons,
    }
    provenance = (immutable_input or {}).get('provenance', {})
    findings = [ReviewFinding.from_item({**committed_finding_item(claim), 'line': claim['payload']['line']})
                for claim in claims]
    artifact = {
        'schema_version': IMMUTABLE_FINDINGS_SCHEMA_VERSION, 'repo': provenance.get('repository', 'r' * 256),
        'pr_number': provenance.get('pr_number', 2**63), 'head_sha': '0' * 64,
        'run_info': f"Committed review {coverage['run_id']}", 'kind': 'review', 'diagrams': None,
        'findings': [placement_entry(InlineComment(finding=finding, posted_line=10**10 - 1))
                     for finding in findings if finding is not None],
        'review_warnings': [], 'terminal_result': terminal,
        **({'immutable_input': immutable_input} if immutable_input is not None else {}),
    }
    return len(_artifact_payload(artifact))


def write_findings_artifact(path: Path, artifact: dict[str, Any]) -> None:
    """Write UTF-8 JSON with parent creation, enforcing the cap on exact output bytes.

    Over the cap, a review drops optional parts in a fixed order, each only while still over: its
    review context (trimmed, then whole), diagrams, then warnings. Findings and coverage always stay.
    """
    try:
        _validate_artifact(artifact)
        payload = _artifact_payload(artifact)
        attribution = published_attribution_bytes(artifact.get('terminal_result', {}))
        if len(payload) - attribution > MAX_ARTIFACT_BYTES:
            core = {key: value for key, value in artifact.items() if key != 'review_context'}
            dropped = ['review context'] if 'review_context' in artifact else []
            for key, empty in (('diagrams', None), ('review_warnings', [])) if artifact['kind'] == 'review' else ():
                if core[key] and len(_artifact_payload(core)) - attribution > MAX_ARTIFACT_BYTES:
                    core[key] = empty
                    dropped.append(key.replace('_', ' '))
            core_payload = _artifact_payload(core)
            _enforce_max_artifact_bytes(len(core_payload) - attribution)
            if dropped != ['review context']:
                payload = core_payload
            else:
                fitted = {**core, 'review_context': copy.deepcopy(artifact['review_context'])}
                context = fitted['review_context']
                while len(payload) - attribution > MAX_ARTIFACT_BYTES:
                    verification = context['verification']
                    if context['author_reported'] is not None:
                        context['author_reported'] = None
                    elif context['scopes']:
                        context['scopes'].pop()
                        context['scopes_omitted'] += 1
                    elif verification['value']:
                        priority = {'test-verdict.json': 2, 'remote-ci-verdict.json': 1}
                        name = min(verification['value'], key=lambda key: (priority.get(key, 0), key))
                        omitted = verification.setdefault('omitted_artifacts', [])
                        if name not in omitted:
                            if len(omitted) == 16:
                                payload = core_payload
                                break
                            omitted.append(name)
                        verification['value'].pop(name)
                        verification['value'] = verification['value'] or None
                        verification['status'] = 'failed'
                    else:
                        payload = core_payload
                        break
                    payload = _artifact_payload(fitted)
            logging.getLogger(__name__).warning('Optional %s omitted to fit the findings artifact budget',
                                                ', '.join(dropped))
        _enforce_max_artifact_bytes(len(payload) - attribution)
        atomic_write_bytes(path, payload)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise FindingsValidationError(f"artifact write failed: {path}: {exc}") from exc


def _artifact_payload(artifact: dict[str, Any]) -> bytes:
    """Use the exact published encoding for both capacity checks and final bytes."""
    return (json.dumps(artifact, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def load_findings_artifact(
    path: Path,
    *,
    expected_repo: str,
    expected_pr_number: int,
    expected_head_sha: str,
    expected_run_id: str | None = None,
    expected_base_sha: str | None = None,
    expected_comparison_sha: str | None = None,
) -> FindingsArtifact:
    """Validate untrusted output against event facts before privileged posting.

    Check size before reading, then JSON, schema and independently trusted identity.
    Immutable artifacts additionally require requested base and comparison facts;
    their captured provenance never supplies publisher authority.
    """
    try:
        size = path.stat().st_size
        _enforce_max_artifact_bytes(size, MAX_RAW_ARTIFACT_BYTES)
        with path.open('rb', buffering=0) as stream:
            captured = stream.read(MAX_RAW_ARTIFACT_BYTES + 1)
        _enforce_max_artifact_bytes(len(captured), MAX_RAW_ARTIFACT_BYTES)
        raw = captured.decode('utf-8')
    except (OSError, UnicodeError) as exc:
        raise FindingsValidationError(f"artifact read failed: {path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise FindingsValidationError(f"artifact JSON parse failed: {exc}") from exc

    _validate_artifact(data)
    try:
        _enforce_max_artifact_bytes(
            len(_artifact_payload(data)) - published_attribution_bytes(data.get('terminal_result', {})))
    except (ValueError, TypeError, RecursionError) as exc:
        raise FindingsValidationError(f'artifact size encoding failed: {exc}') from exc

    if data['schema_version'] == IMMUTABLE_FINDINGS_SCHEMA_VERSION and (
        type(expected_pr_number) is not int or expected_pr_number <= 0
    ):
        raise FindingsValidationError('immutable publisher requires an exact positive trusted PR number')

    for field_name, expected in (
        ("repo", expected_repo),
        ("pr_number", expected_pr_number),
        ("head_sha", expected_head_sha),
    ):
        declared = data[field_name]
        if declared != expected:
            raise FindingsValidationError(
                f"artifact {field_name} {declared!r} does not match event-derived {field_name} {expected!r}"
            )

    if data['schema_version'] == IMMUTABLE_FINDINGS_SCHEMA_VERSION:
        provenance = data['immutable_input']['provenance']
        for field_name, expected_binding in (('requested_base_sha', expected_base_sha),
                                             ('comparison_base_sha', expected_comparison_sha)):
            if expected_binding is None:
                raise FindingsValidationError(f'immutable artifact requires independently trusted {field_name}')
            if provenance[field_name] != expected_binding:
                raise FindingsValidationError(
                    f'artifact {field_name} {provenance[field_name]!r} does not match trusted '
                    f'{field_name} {expected_binding!r}'
                )

    if expected_run_id is not None:
        declared = data.get("terminal_result", {}).get("run_id")
        if declared != expected_run_id:
            raise FindingsValidationError(
                f"artifact run_id {declared!r} does not match expected run_id {expected_run_id!r}"
            )

    return FindingsArtifact(**{**data, 'findings': tuple(placement_from_entry(entry) for entry in data['findings']),
                               'review_warnings': tuple(data['review_warnings'])})

