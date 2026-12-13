"""The versioned result file a local review writes with ``--result-out`` (``daydream.review-result.v1``).

Each run context owns one ``RunOutcome``: the local review capture records the comparison it accepted,
terminal finalization records the sealed review in every pipeline state, the runner records the evidence it
froze, and ``runner.run`` writes the file once, after evidence finalization, whatever the run returned or
raised. The exit code cannot tell a complete review from an incomplete one; ``state`` can. The schema, exit
codes and the headless contract they belong to are documented in docs/headless.md.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import anyio
from pydantic import JsonValue

import daydream
from daydream.git.models import GitError
from daydream.redaction import environment_secrets, redact
from daydream.repo_config import StrictModel
from daydream.review_result import validate_terminal_result

if TYPE_CHECKING:
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_result import FinalizedReview

# A complete or incomplete review exits 0; any other failure EXIT_FAILED; SIGINT or SIGTERM EXIT_CANCELLED.
EXIT_FAILED = 1
EXIT_CANCELLED = 130

type State = Literal["complete", "incomplete", "failed", "cancelled"]


class AnalyzedComparison(StrictModel):
    """The comparison a local review captured: the commit ``--base`` named, head, merge base and diff key.

    ``diff_key`` is the SHA-256 of the analyzed diff's UTF-8 bytes; ``source_id`` names captured working-tree
    content and is null when the review read the committed head.
    """

    base_sha: str
    head_sha: str
    merge_base_sha: str
    diff_key: str
    source_id: str | None


class ReviewResult(StrictModel):
    """One run's result file; its findings pass the redaction policy evidence records do."""

    schema_version: Literal["daydream.review-result.v1"] = "daydream.review-result.v1"
    state: State
    exit_code: int
    daydream_version: str
    session_id: str | None
    evidence: Literal["complete", "partial"] | None
    analyzed: AnalyzedComparison | None
    reason_codes: list[str]
    findings: list[dict[str, JsonValue]]
    usage: dict[str, JsonValue]


def exit_status(exc: BaseException) -> int:
    """The process exit code of a run that raised *exc*: a ``SystemExit``'s own code, ``EXIT_CANCELLED`` for a
    signal's ``KeyboardInterrupt`` or cancellation (even grouped), otherwise ``EXIT_FAILED``."""
    if isinstance(exc, SystemExit):
        return exc.code if isinstance(exc.code, int) else 0 if exc.code is None else EXIT_FAILED
    kinds = (KeyboardInterrupt, anyio.get_cancelled_exc_class())
    grouped = isinstance(exc, BaseExceptionGroup) and exc.split(kinds)[1] is None
    return EXIT_CANCELLED if grouped or isinstance(exc, kinds) else EXIT_FAILED


@dataclass
class RunOutcome:
    """What one run captured, sealed and froze, recorded where each fact is observed."""

    analyzed: AnalyzedComparison | None = None
    review: FinalizedReview | None = None
    session_id: str | None = None
    evidence: Literal["complete", "partial"] | None = None

    def accept_comparison(self, captured: IsolatedRepo, base_sha: str, expected_diff_key: str | None) -> None:
        """Record the captured comparison, then refuse it when its diff is not the one the caller expected."""
        diff_key = hashlib.sha256(captured.diff.encode()).hexdigest()
        self.analyzed = AnalyzedComparison(base_sha=base_sha, head_sha=captured.head_sha,
                                           merge_base_sha=captured.base_sha, diff_key=diff_key,
                                           source_id=captured.source_id)
        if expected_diff_key is not None and expected_diff_key != diff_key:
            raise GitError(f"The captured diff (SHA-256 {diff_key}) differs from --expected-diff "
                           f"(SHA-256 {expected_diff_key}); check the base and head, then rerun.")

    def result(self, exit_code: int) -> ReviewResult:
        """The result file of a run that ended with ``exit_code``."""
        review = self.review
        terminal = None if review is None else validate_terminal_result(review.terminal_result)
        state: State = ("cancelled" if exit_code == EXIT_CANCELLED else "failed" if exit_code or terminal is None
                        else terminal.analysis_state)
        return ReviewResult(
            state=state, exit_code=exit_code, daydream_version=daydream.__version__, session_id=self.session_id,
            evidence=self.evidence, analyzed=self.analyzed,
            reason_codes=[] if terminal is None else [str(code) for code in terminal.reason_codes],
            findings=[] if review is None else redact(review.items, literals=environment_secrets(os.environ)).value,
            usage={} if review is None else review.usage)
