"""Synchronous admission for one live native review assignment.

The native agent (Pi, Claude through the Agent SDK, or the Codex or Antigravity CLI) owns ordinary
reads and tool execution. This binding owns one domain callback and charges the
invocation's budget ledger (its absolute deadline and tool-call count) across
short-lived per-attempt endpoints. Acceptance runs on the event-loop thread
without an await, so authority closure and state installation have an
unambiguous order.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Set
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Literal

import anyio
from jsonschema import Draft202012Validator

from daydream import clock, host_tool_state as state
from daydream.redaction import redact_structured_text
from daydream.review_budget import BudgetLedger

MAX_FRAME_BYTES = 256 * 1024
MAX_ARGUMENT_BYTES = 128 * 1024
_MAX_RESULT_BYTES = 128 * 1024
_MAX_REJECTION_BYTES = 1024
_MAX_ITEMS = 32768
_MAX_DEPTH = 64
_CALLBACK_TIMEOUT_S = 3.0
SETUP_TIMEOUT_S = 5.0
CLEANUP_TIMEOUT_S = 2.0
NATIVE_SUBMIT = "structured_output"
# Conservative byte/token ratio for preflight only; providers tokenize differently.
BYTES_PER_TOKEN_ESTIMATE = 3
# Pi 1.6.0 compaction defaults (dist/core/compaction) when native settings omit them.
PI_DEFAULT_COMPACTION = {"reserve_tokens": 16384, "keep_recent_tokens": 20000}
# Correctable denials and rejected submissions of the protected start before the binding fails closed.
PROTECTED_DENIAL_LIMIT = 32


class HostToolRejected(Exception):
    """Explicitly correctable payload failure before any domain mutation."""

    def __init__(self, message: str, *, code: str = "invalid_submission") -> None:
        super().__init__(_bounded_message(message))
        self.code = _bounded_message(code, limit=64)


HostToolFailureCode = Literal[
    "input_unavailable", "evidence_incomplete", "authority_closed", "deadline_expired", "capacity_exhausted",
    "native_correlation", "native_readiness", "invalid_frame", "callback_failed", "invalid_result",
    "native_capacity",
]


@dataclass(frozen=True)
class HostTool:
    """One charged nonterminal model tool served synchronously by the host.

    ``mutating`` callbacks install domain state at the same closure-first
    boundary as terminal acceptance; an unexpected failure is indeterminate.
    Read-only callbacks never change domain state.
    """

    schema: dict[str, Any]
    callback: Callable[[dict[str, Any]], dict[str, Any]]
    mutating: bool = False


@dataclass(frozen=True)
class NativeCapacityRequirement:
    """Whole-invocation bytes that must fit the native model before provider work."""

    largest_tool_result_bytes: int
    submission_bytes: int


def _bounded_message(message: str, *, limit: int = _MAX_REJECTION_BYTES) -> str:
    return redact_structured_text(message).encode("utf-8", errors="replace")[:limit].decode("utf-8", errors="ignore")


class HostToolFatal(Exception):
    """Trusted terminal host outcome; native details cannot assert this guarantee."""

    def __init__(self, message: str, *, code: HostToolFailureCode, preacceptance: bool = True) -> None:
        suffix = (" Changing the submission cannot resolve this failure." if preacceptance else
                  " Acceptance may already have occurred; do not resubmit.")
        super().__init__(_bounded_message(message, limit=768) + suffix)
        self.code = code
        # Its stop's backend category; the binding's deadline is the ledger's own limit.
        self.category = code.upper()
        if code == "deadline_expired":
            self.reason_code = "host_wall_budget_exhaustion"
        self.preacceptance = preacceptance
        self.outcome: Literal["fatal", "indeterminate"] = "fatal" if preacceptance else "indeterminate"


class HostToolCallBudgetExceeded(HostToolFatal):
    """The ledger's tool-call allocation cannot authorize further work."""

    reason_code = "host_tool_budget_exhaustion"

    def __init__(self, message: str, *, preacceptance: bool = True) -> None:
        super().__init__(message, code="capacity_exhausted", preacceptance=preacceptance)


class UnsubmittedTurn(Exception):
    """A completed native turn with nothing accepted or failed: one fresh attempt, then ``missing_output``."""

    category = "STREAM_TRUNCATION"
    max_retries = 1
    reason_code = "missing_output"


def _valid_call_id(call_id: Any) -> bool:
    try:
        return isinstance(call_id, str) and 0 < len(call_id.encode("utf-8", errors="strict")) <= 512
    except UnicodeError:
        return False


def _submission_schema_error(arguments: Any, schema: dict[str, Any] | None) -> str | None:
    if not isinstance(arguments, dict):
        return "Invalid terminal submission schema at $: submit a JSON object"
    if schema is None:
        return None
    error = next(Draft202012Validator(schema).iter_errors(arguments), None)
    if error is None:
        return None
    # Select a union branch only when the submitted types/valid properties
    # identify it. Otherwise explain all shapes, rather than suggesting a repair
    # for an unrelated alternative (for example a supporting selector's basis).
    while error.validator in {"anyOf", "oneOf"} and error.context:
        scores = []
        for option in error.validator_value:
            kind = option.get("type")
            matching_type = int(kind is not None and Draft202012Validator({"type": kind}).is_valid(error.instance))
            fields = option.get("properties", {})
            present = [key for key in fields if isinstance(error.instance, dict) and key in error.instance]
            matching_fields = sum(Draft202012Validator(fields[key]).is_valid(error.instance[key]) for key in present)
            scores.append((matching_type, matching_fields, len(present)))
        best = max(scores)
        if scores.count(best) != 1:
            break
        branch = scores.index(best)
        children = [child for child in error.context if child.schema_path and child.schema_path[0] == branch]
        if not children:
            break
        error = max(children, key=lambda item: len(item.absolute_path))
    # Never use jsonschema's message: it can include complete submitted contents.
    path = "$" + "".join(f"[{part}]" if isinstance(part, int) else f"[{json.dumps(part)}]"
                          for part in error.absolute_path)
    rule, limit = error.validator, error.validator_value
    if rule == "required":
        missing = [field for field in limit if field not in error.instance]
        correction = f"add required fields {json.dumps(missing)}"
    elif rule == "additionalProperties":
        correction = "remove undeclared fields; use only properties in the tool schema"
    elif rule == "type":
        correction = f"use the required JSON type {json.dumps(limit)}"
    elif rule == "enum":
        correction = f"choose an allowed value from {json.dumps(limit)}"
    elif rule in {"anyOf", "oneOf"}:
        shapes = []
        for option in limit:
            shape = str(option.get("type", "schema alternative"))
            if option.get("required"):
                shape += f" with required fields {json.dumps(option['required'])}"
            if "enum" in option:
                shape += f" from {json.dumps(option['enum'])}"
            shapes.append(shape)
        correction = "use one allowed JSON shape: " + " or ".join(shapes)
    elif rule == "pattern":
        correction = f"use a string matching the required pattern {json.dumps(limit)}"
    elif rule in {"maxItems", "maxLength", "maximum"}:
        unit = {"maxItems": "items", "maxLength": "characters", "maximum": "as a numeric value"}[rule]
        correction = f"reduce this field to at most {limit} {unit}"
    elif rule in {"minItems", "minLength", "minimum"}:
        unit = {"minItems": "items", "minLength": "characters", "minimum": "as a numeric value"}[rule]
        correction = f"provide at least {limit} {unit} in this field"
    else:
        correction = f"match this field's {rule} constraint in the tool schema"
    return _bounded_message(f"Invalid terminal submission schema at {path}: {correction}")


class HostToolBinding:
    """One review capability charging one budget ledger, with attempt-local correlation.

    ``budget`` is the invocation's ledger; a bare ``deadline`` builds one.
    """

    def __init__(self, *, deadline: float | None = None, budget: BudgetLedger | None = None,
                 accept: Callable[[Any], dict[str, Any]],
                 allowed_tools: Set[str] | None = None, host_tools: Mapping[str, HostTool] | None = None,
                 reserves: Mapping[str, Any] | None = None,
                 native_requirement: NativeCapacityRequirement | None = None,
                 protected_submission: bool = False, validate: Callable[[], None] | None = None) -> None:
        if budget is None:
            budget = BudgetLedger("host_tools", start_floor=1,
                                  deadline=deadline if type(deadline) in {int, float} else None)
        budget.anchor()
        if budget.deadline is None or type(budget.deadline) not in {int, float} or not math.isfinite(budget.deadline):
            raise ValueError("host tools require a finite absolute monotonic deadline")
        if not callable(accept):
            raise TypeError("host tools require a synchronous acceptance callback")
        self.budget = budget
        # ``calls`` records every admitted native start identity once; ``denied_starts`` are the
        # subset refused to keep the protected submission start, or refunded as its rejected submission.
        # ``submissions`` are the starts of structured_output or a mutating host tool, whatever their outcome.
        self.calls = self.rejections = self.denied_starts = self.submissions = 0
        self.protected_submission = protected_submission
        # A slow check an endpoint may run off its loop before a mutating callback; ``validated``
        # is true only inside the callback that directly follows a successful run.
        self.validate, self.validated = validate, False
        self.state: state.BindingState[HostToolFatal] = state.Closed()
        self.native_settled = self.cleanup_complete = False
        self._accept = accept
        self.allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        # Set only through configure_schema and restrict.
        self.schema: dict[str, Any] | None = None
        self._session_active = self._cleanup_failed = self._final_charged = False
        self._admitted: set[str] = set()
        self._pending: dict[str, str] = {}
        self._late_cleanup: set[asyncio.Task[None]] = set()
        self.host_tools: dict[str, HostTool] = dict(host_tools or {})
        if NATIVE_SUBMIT in self.host_tools:
            raise ValueError("the terminal submission tool cannot be a nonterminal host tool")
        self.reserves = dict(reserves or {})
        self.native_requirement = native_requirement
        self.prompt_bytes = 0
        self.native_limits: dict[str, Any] | None = None
        self._host_pending: dict[str, str] = {}
        # Domain state a retried attempt's fresh conversation is shown after its dispatch-time first message.
        self.retry_context: Callable[[], str] | None = None

    @property
    def deadline(self) -> float:
        assert self.budget.deadline is not None
        return self.budget.deadline

    @property
    def accepted(self) -> bool:
        return state.acceptance(self.state) is not None

    @property
    def accepted_result(self) -> dict[str, Any] | None:
        return None if (accepted := state.acceptance(self.state)) is None else accepted.result

    @property
    def possibly_accepted(self) -> bool:
        return state.possibly_accepted(self.state)

    @property
    def authority_open(self) -> bool:
        return state.authority_open(self.state)

    @property
    def closed(self) -> bool:
        """Permanently revoked: accepted, failed or finally closed."""
        return state.permanently_closed(self.state)

    @property
    def fatal_error(self) -> HostToolFatal | None:
        return self.state.error if isinstance(self.state, state.Failed) else None

    @property
    def remaining_tool_calls(self) -> int | None:
        return self.budget.remaining_tool_calls

    def configure_schema(self, schema: dict[str, Any]) -> None:
        """Bind readiness and native argument validation to the model-facing schema."""
        if self._session_active or self.possibly_accepted:
            raise ValueError("cannot change an active host submission schema")
        self.schema = json.loads(json.dumps(schema, ensure_ascii=False, allow_nan=False))

    def restrict(self, *, allowed_tools: Set[str]) -> None:
        """Narrow the granted tools; a grant is never widened."""
        self.allowed_tools = (frozenset(allowed_tools) if self.allowed_tools is None
                               else self.allowed_tools & allowed_tools)

    def _check_open(self, *, preacceptance: bool | None = None) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error
        if clock.monotonic() >= self.deadline:
            raise self._fatal("Host-tool absolute deadline expired", code="deadline_expired",
                              preacceptance=preacceptance)
        if not self.authority_open:
            raise self._fatal("Host-tool authority is closed", code="authority_closed", preacceptance=preacceptance)

    def ensure_open(self) -> None:
        """Recheck authority immediately before the domain installs prepared state."""
        self._check_open(preacceptance=not self.accepted)

    def fail(self, error: HostToolFatal) -> HostToolFatal:
        """Retain the first terminal host condition and synchronously revoke authority."""
        self.state = failed = state.failed(self.state, error)
        self._pending.clear()
        self._host_pending.clear()
        return failed.error

    def _fatal(self, message: str, *, code: HostToolFailureCode,
               preacceptance: bool | None = None) -> HostToolFatal:
        self.rejections += 1
        return self.fail(HostToolFatal(message, code=code, preacceptance=(not self.possibly_accepted
                                      if preacceptance is None else preacceptance)))

    def _reject(self, message: str, *, code: str = "invalid_submission") -> HostToolRejected | HostToolFatal:
        self.rejections += 1
        if self.possibly_accepted:
            return self.fail(HostToolFatal("Host callback could not confirm a new submission after terminal acceptance",
                                          code="native_correlation", preacceptance=False))
        rejection = HostToolRejected(message, code=code)
        if self.budget.remaining_tool_calls == 0:
            if self.protected_submission and self._final_charged:
                # The reserved start was charged for the submission being judged: refund it so the
                # rejection stays correctable, within the bound on denied starts.
                self.denied_starts += 1
                if self.denied_starts <= PROTECTED_DENIAL_LIMIT:
                    self.budget.refund(self.budget.charged - 1)
                    return rejection
            fatal = HostToolCallBudgetExceeded(
                "Tool-call allocation exhausted; no calls remain for correction. "
                f"Rejected submission: {rejection}", preacceptance=not self.possibly_accepted)
            fatal.__cause__ = rejection
            return self.fail(fatal)
        return rejection

    def _arguments_key(self, arguments: Any) -> str:
        try:
            encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False, sort_keys=True,
                                 separators=(",", ":"))
            byte_count = len(encoded.encode("utf-8", errors="strict"))
        except (TypeError, ValueError, UnicodeError, RecursionError):
            raise self._reject("Invalid structured_output arguments; submit a JSON object "
                               "with valid UTF-8 text") from None
        if byte_count > MAX_ARGUMENT_BYTES:
            raise self._reject(f"The entire structured_output argument object exceeds {MAX_ARGUMENT_BYTES} UTF-8 "
                               "bytes; reduce the submitted arguments before retrying")
        return encoded

    def admit(self, call_id: Any, name: Any, arguments: Any, *, terminal: bool = False,
              malformed: bool | str = False) -> None:
        """Charge real starts to the ledger before native validation; only sole final calls can submit.

        Pi awaits this admission before it emits the start. A protected binding keeps
        its last start for the terminal submission: any other start that would take it
        is correctably denied, never charged.
        """
        self._check_open()
        if not _valid_call_id(call_id) or not isinstance(name, str) or not name or len(name) > 256:
            raise self._fatal("Invalid native tool identity or name prevents host correlation",
                              code="native_correlation")
        if call_id in self._admitted:
            raise self._fatal("Native tool identity was already charged; repeated starts cannot be correlated",
                              code="native_correlation")
        self.calls += 1
        self._admitted.add(call_id)
        self.submissions += name == NATIVE_SUBMIT or name in self.host_tools and self.host_tools[name].mutating
        remaining = self.budget.remaining_tool_calls
        if (remaining is not None and self.protected_submission and remaining <= 1
                and not self.possibly_accepted and not (name == NATIVE_SUBMIT and terminal is True)):
            # The last start belongs to structured_output: refuse this one without
            # charging it or closing authority, so the model can still submit.
            self.denied_starts += 1
            self.rejections += 1
            if self.denied_starts > PROTECTED_DENIAL_LIMIT:
                raise self.fail(HostToolCallBudgetExceeded(
                    f"More than {PROTECTED_DENIAL_LIMIT} starts were denied after the remaining tool start was "
                    "reserved for structured_output; no further native calls are authorized",
                    preacceptance=not self.possibly_accepted))
            raise HostToolRejected(
                "Tool start denied: the remaining tool start is reserved for structured_output. Submit your final "
                "batch now with structured_output alone, truthfully marking unfinished targets.",
                code="capacity_protected")
        if not self.budget.charge():
            self.rejections += 1
            raise self.fail(HostToolCallBudgetExceeded(
                "Tool-call allocation exhausted; no further native calls are authorized",
                preacceptance=not self.possibly_accepted))
        self._final_charged = name == NATIVE_SUBMIT
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise self._reject("This tool is not granted by the operator's read-only policy; use only granted tools",
                               code="permission_denied")
        if malformed:
            raise self._reject(malformed if isinstance(malformed, str) else
                               "Invalid bounded host frame; reduce the submitted argument size and nesting")
        if name in self.host_tools:
            self._host_pending[call_id] = name
        if name == NATIVE_SUBMIT:
            if terminal is not True:
                raise self._reject("Submit structured_output alone in a completed native generation")
            key = self._arguments_key(arguments)
            if schema_error := _submission_schema_error(arguments, self.schema):
                raise self._reject(schema_error)
            self._pending[call_id] = key

    def observe_start(self, call_id: Any, name: Any) -> None:
        """Count once a native start that admits no domain work, such as one refused natively.

        With authority open it is admitted like any start (charged, or denied without charge
        for a protected start) and an exhausted allowance fails closed. With authority closed,
        including after acceptance, it is never charged.
        """
        if self.authority_open and call_id not in self._admitted:
            with suppress(HostToolRejected):
                self.admit(call_id, name, None)

    def submit(self, call_id: Any, arguments: Any) -> dict[str, Any]:
        """Synchronously accept once, immediately after the final authority/deadline check."""
        acceptance = state.acceptance(self.state)
        if acceptance is None:
            self._check_open()
        # Until it matches an admitted final call, a submission has charged no start of its own.
        self._final_charged = False
        key = self._arguments_key(arguments)
        if acceptance is not None and acceptance.identity == (call_id, key):
            return acceptance.result
        self._check_open()
        if self.possibly_accepted:
            raise self._fatal("This invocation has already entered terminal acceptance", code="native_correlation")
        if not isinstance(call_id, str) or self._pending.pop(call_id, None) != key:
            raise self._fatal("Host callback has no matching completed native terminal call", code="native_correlation")
        self._final_charged = True
        if schema_error := _submission_schema_error(arguments, self.schema):
            raise self._reject(schema_error)
        # All payload/identity checks precede this final synchronous boundary.
        # There is deliberately no await or detached thread between the check
        # and domain installation. The callback must preflight its result before
        # changing state; uncertain unexpected failures prohibit automatic replay.
        self._check_open()
        result = self._run_acceptance(arguments)
        try:
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if not isinstance(result, dict) or len(encoded.encode("utf-8", errors="strict")) > _MAX_RESULT_BYTES:
                raise ValueError("invalid canonical result")
            admitted: dict[str, Any] = json.loads(encoded)
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            raise self.fail(HostToolFatal("Host acceptance returned an invalid canonical result", code="invalid_result",
                                          preacceptance=False)) from exc
        self.state = state.Accepted(admitted, (call_id, key))
        self._pending.clear()
        return admitted

    def _run_acceptance(self, arguments: Any) -> object:
        """Run the callback once: a refusal reopens authority; anything uncertain prohibits replay."""
        self.state = state.Accepting()
        try:
            return self._accept(arguments)
        except HostToolRejected as exc:
            self.state = state.refused(self.state)
            raise self._reject(str(exc), code=exc.code) from exc
        except HostToolFatal as exc:
            if exc.preacceptance:
                self.state = state.refused(self.state)
            raise self.fail(exc)
        except Exception as exc:
            raise self.fail(HostToolFatal("Host acceptance callback failed unexpectedly", code="callback_failed",
                                          preacceptance=False)) from exc
        except BaseException:
            self.close_authority()
            raise

    def capacity(self) -> dict[str, Any]:
        """Current host ledger, distinct from any dispatch-time snapshot in instructions."""
        return {
            "basis": "current host ledger after charging this call; supersedes dispatch-time snapshots",
            "remaining_tool_calls": self.remaining_tool_calls,
            "remaining_s": round(max(0.0, self.deadline - clock.monotonic()), 3),
            "protected": dict(self.reserves),
            "protected_submission_calls": 1 if self.protected_submission else 0,
            "denied_starts": self.denied_starts,
        }

    def call(self, call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
        """Serve one charged nonterminal host tool exactly once for its admitted start."""
        self._check_open()
        self._final_charged = False
        if self.possibly_accepted:
            raise self._fatal("This invocation has already entered terminal acceptance", code="native_correlation")
        if (not isinstance(call_id, str) or not isinstance(name, str)
                or self._host_pending.pop(call_id, None) != name or name not in self.host_tools):
            raise self._fatal("Host tool call has no matching unused admitted start", code="native_correlation")
        tool = self.host_tools[name]
        if schema_error := _submission_schema_error(arguments, tool.schema):
            raise self._reject(schema_error.replace("terminal submission", f"{name} argument"))
        self._check_open()
        try:
            result_obj: object = tool.callback(arguments)
        except HostToolRejected as exc:
            raise self._reject(str(exc), code=exc.code) from exc
        except HostToolFatal as exc:
            raise self.fail(exc) from exc
        except Exception as exc:
            raise self.fail(HostToolFatal(f"Host {name} callback failed unexpectedly", code="callback_failed",
                                          preacceptance=not tool.mutating)) from exc
        try:
            if not isinstance(result_obj, dict):
                raise TypeError("invalid host tool result")
            encoded = json.dumps({**result_obj, "capacity": self.capacity()}, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":"))
            if len(encoded.encode("utf-8", errors="strict")) > _MAX_RESULT_BYTES:
                raise ValueError("invalid host tool result")
            response: dict[str, Any] = json.loads(encoded)
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            raise self.fail(HostToolFatal(f"Host {name} returned an invalid bounded result", code="invalid_result",
                                          preacceptance=not tool.mutating)) from exc
        return response

    def check_native_limits(self, reported: Any) -> dict[str, Any]:
        """Record native model/compaction limits and refuse a whole invocation that cannot fit."""
        model = reported.get("model") if isinstance(reported, dict) else None
        settings = reported.get("compaction") if isinstance(reported, dict) else None
        def positive(value: Any) -> int | None:
            return value if type(value) is int and value > 0 else None
        evidence: dict[str, Any] = {
            "context_window": positive(model.get("context_window")) if isinstance(model, dict) else None,
            "max_tokens": positive(model.get("max_tokens")) if isinstance(model, dict) else None,
            "compaction_enabled": settings.get("enabled") if isinstance(settings, dict)
            and type(settings.get("enabled")) is bool else None,
        }
        for key, default in PI_DEFAULT_COMPACTION.items():
            value = positive(settings.get(key)) if isinstance(settings, dict) else None
            evidence[key] = value if value is not None else default
            evidence[f"{key}_source"] = "native_settings" if value is not None else "pi_1.6.0_default"
        self.native_limits = evidence
        requirement = self.native_requirement
        if requirement is not None:
            def tokens(size: int) -> int:
                return -(-size // BYTES_PER_TOKEN_ESTIMATE)
            context = (tokens(self.prompt_bytes + requirement.largest_tool_result_bytes + requirement.submission_bytes)
                       + evidence["reserve_tokens"] + evidence["keep_recent_tokens"])
            output = tokens(requirement.submission_bytes)
            evidence.update(required_context_tokens=context, required_output_tokens=output)
            if evidence["context_window"] is None or evidence["max_tokens"] is None:
                raise self._fatal("Native model context/output limits are unavailable before provider work; "
                                  "declare contextWindow and maxTokens in the native model registry",
                                  code="native_capacity")
            if evidence["context_window"] < context or evidence["max_tokens"] < output:
                raise self._fatal(
                    f"Native model limits cannot fit this review invocation: needs contextWindow >= {context} "
                    f"(instructions, largest tool result, bounded submission, compaction reserve and kept "
                    f"context) and maxTokens >= {output}; observed contextWindow "
                    f"{evidence['context_window']} and maxTokens {evidence['max_tokens']}. Select a model "
                    "with larger native limits or adjust native compaction settings.", code="native_capacity")
        return evidence

    @asynccontextmanager
    async def attempt[E: HostToolEndpoint](self, endpoint: Callable[[HostToolBinding], E]) -> AsyncIterator[E]:
        """Open one attempt's endpoint; unaccepted retries keep the ledger and its deadline."""
        if self.fatal_error is not None:
            raise self.fatal_error
        if self.closed:
            raise self._fatal("Host-tool authority is closed", code="authority_closed")
        if self._session_active or self.possibly_accepted or self._cleanup_failed:
            raise ValueError("host-tool binding cannot start another native attempt")
        if clock.monotonic() >= self.deadline:
            raise self._fatal("Host-tool absolute deadline expired before native setup", code="deadline_expired")
        self._session_active = True
        self.cleanup_complete = self.native_settled = False
        self._admitted.clear()
        self._pending.clear()
        self._host_pending.clear()
        server = endpoint(self)
        try:
            try:
                async with asyncio.timeout(min(SETUP_TIMEOUT_S, max(0, self.deadline - clock.monotonic()))):
                    await server.start()
            except TimeoutError as exc:
                if clock.monotonic() >= self.deadline:
                    raise self._fatal("Host-tool absolute deadline expired during native setup",
                                      code="deadline_expired") from exc
                raise
            self.state = state.Open()
            self._check_open()
            yield server
        finally:
            self.close_attempt()
            with anyio.CancelScope(shield=True):
                try:
                    async with asyncio.timeout(CLEANUP_TIMEOUT_S):
                        await server.close()
                        await asyncio.gather(*self._late_cleanup, return_exceptions=True)
                except TimeoutError:
                    self.mark_cleanup_failed()
                    # Direct assignment widens mypy's narrowed `_cleanup_failed` from the entry guard above.
                    self._cleanup_failed = True
            self._session_active = False
            self.cleanup_complete = not self._cleanup_failed and not self._late_cleanup and server.closed

    async def start[T](self, operation: Coroutine[Any, Any, T],
                       cleanup: Callable[[T], Coroutine[Any, Any, None]]) -> T:
        """Keep process ownership when native startup returns after cancellation."""
        task = asyncio.create_task(operation)
        try:
            return await asyncio.shield(task)
        except BaseException:
            self.close_attempt()
            joined = False
            try:
                with anyio.CancelScope(shield=True):
                    async with asyncio.timeout(CLEANUP_TIMEOUT_S):
                        await cleanup(await asyncio.shield(task))
                        joined = True
            except Exception:
                pass  # Preserve the original startup failure.
            finally:
                if not joined and not task.cancelled() and (not task.done() or task.exception() is None):
                    self.mark_cleanup_failed()

                    def finish(completed: asyncio.Task[T]) -> None:
                        if not completed.cancelled() and completed.exception() is None:
                            self.track_cleanup(cleanup(completed.result()))

                    task.add_done_callback(finish)
            raise

    def track_cleanup(self, cleanup: Coroutine[Any, Any, Any]) -> None:
        """Own late transport cleanup without writing frozen evidence."""
        task = asyncio.create_task(cleanup)
        self._late_cleanup.add(task)

        def finished(completed: asyncio.Task[None]) -> None:
            self._late_cleanup.discard(completed)
            if completed.cancelled() or completed.exception() is not None:
                self.mark_cleanup_failed()

        task.add_done_callback(finished)

    def mark_cleanup_failed(self) -> None:
        self._cleanup_failed = True
        self.cleanup_complete = False

    def close_authority(self) -> None:
        """Permanently revoke the capability before joining native resources."""
        self._revoke(state.Closed(final=True))

    def close_attempt(self) -> None:
        """Revoke this transport; a permitted live retry keeps the ledger."""
        self._revoke(state.Closed())

    def _revoke(self, closed: state.Closed) -> None:
        self.state = state.revoked(self.state, closed)
        self._pending.clear()
        self._host_pending.clear()


class HostToolEndpoint:
    """One attempt's native callback transport for a binding, served by an adapter.

    Each transport offers exactly ``schemas()`` and becomes ``ready`` only after the
    native agent confirms its tools before provider work. A retired endpoint cannot
    act on, or revoke, a newer attempt of the same binding.
    """

    def __init__(self, binding: HostToolBinding) -> None:
        self.binding = binding
        self.ready = False
        self.closed = False
        self._closing = False

    async def admitted[T](self, name: Any, callback: Callable[[], T]) -> T:
        """Serve one call synchronously on the loop, after the binding's slow check for a mutating one.

        The check runs on a worker thread, so the loop serves other requests meanwhile. A failed
        check is left to the callback, which repeats and reports it.
        """
        tool = self.binding.host_tools.get(name) if isinstance(name, str) else None
        if self.binding.validate is not None and (name == NATIVE_SUBMIT or tool is not None and tool.mutating):
            with suppress(Exception):
                await asyncio.to_thread(self.binding.validate)
                self.binding.validated = True
        try:
            return callback()
        finally:
            self.binding.validated = False

    def host_schemas(self) -> dict[str, Any]:
        return {name: tool.schema for name, tool in sorted(self.binding.host_tools.items())}

    def schemas(self) -> dict[str, Any]:
        """Exact model-visible schemas: nonterminal host tools, then the terminal submission."""
        return {**self.host_schemas(), NATIVE_SUBMIT: self.binding.schema}

    def description(self, name: str) -> str:
        """Model-facing summary of one served tool; the instructions carry its contract."""
        tool = self.binding.host_tools.get(name)
        if tool is None:
            return "Submit the final result. Call this tool alone as your final action."
        if tool.mutating:
            return ("Charged host admission of one bounded batch without ending the assignment; "
                    "see the system instructions.")
        return "Charged read-only host lookup; see the system instructions for its arguments and paging."

    @staticmethod
    def result_blocks(value: dict[str, Any]) -> list[str]:
        """Host metadata as JSON; frozen captured bytes stay their own unescaped text block."""
        content = value.pop("content", None)
        return [json.dumps(value, ensure_ascii=False, separators=(",", ":")),
                *([content] if isinstance(content, str) else [])]

    def current(self) -> bool:
        """Whether a callback may reach the binding; revoked, unfailed and unaccepted authority changes nothing."""
        binding = self.binding
        return not self._closing and (binding.authority_open or binding.accepted or binding.fatal_error is not None)

    def fail(self, error: HostToolFatal) -> HostToolFatal:
        # A retired endpoint cannot revoke a newer attempt on the same binding.
        if self._closing or not self.binding.authority_open:
            return self.binding.fatal_error or error
        return self.binding.fail(error)

    def fatal(self, message: str, *, code: HostToolFailureCode) -> HostToolFatal:
        return self.fail(HostToolFatal(message, code=code, preacceptance=not self.binding.possibly_accepted))

    async def start(self) -> None:
        """Acquire transport resources before authority opens."""

    async def close(self) -> None:
        """Revoke this attempt before its transport resources are released."""
        if not self._closing:
            self.binding.close_attempt()
        self._closing = True
        self.closed = True
