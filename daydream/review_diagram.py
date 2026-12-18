"""Ground a model-proposed sequence diagram against the captured head tree, then render it as Mermaid.

Eligibility, grounding, the omission floor and rendering are deterministic and host-owned: the model
proposes a typed spec whose every element cites ``file:line`` evidence, ungrounded elements are dropped,
and the host renders only what survives. One ``SourceReader`` serves every head-tree read; tree-sitter
definitions come from ``FileAstIndex``. Contract: docs/runtime.md#sequence-diagram.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal, Protocol

from pydantic import Field

from daydream.git.models import FrozenSourceRejected, TextSource
from daydream.redaction import redact_text
from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath, is_test_path, strip_dot_slash
from daydream.tree_sitter_index import LANGUAGE_BY_SUFFIX, Definition, index_for_path

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from daydream.git.snapshot import IsolatedRepo

# Mermaid's default ``maxTextSize``, which GitHub's renderer enforces; grounding caps keep a diagram well inside it.
DIAGRAM_MERMAID_MAX_CHARS = 50_000
MAX_PARTICIPANTS, MAX_MESSAGES, MAX_BLOCKS = 10, 40, 8
MIN_MESSAGES, MIN_PARTICIPANTS = 3, 2
MIN_CODE_FILES, MIN_MODULES = 3, 2
_PARTICIPANT_LABEL, _MESSAGE_LABEL = 40, 80
# Nearest line first, above before below at equal distance, so a snapped citation is reproducible.
_SNAP_OFFSETS = (-1, 1, -2, 2, -3, 3)
_RETURN = re.compile(r"^\s*return\b")
# A keyword opening a statement, not a variable of that name being assigned or dereferenced (``match = ...``).
_BRANCH = re.compile(r"^\s*(?:\}\s*)?(?:if|elif|else|for|while|match|case|switch|select|try|except|catch|loop|"
                     r"default)\b(?!\s*(?:[-+*/%&|^]?=(?!=)|\.))")
RETURN_LINE_RE, BRANCH_LINE_RE = _RETURN, _BRANCH
# Mermaid statement, comment, entity, shape and escape syntax, dropped before the HTML escapes below.
_DROPPED = ";`#|[]{}()\\"
_ESCAPES = (("<", "#lt;"), (">", "#gt;"), ('"', "#quot;"))

type _Name = Annotated[str, Field(min_length=1, max_length=200)]
type _Text = Annotated[str, Field(max_length=400)]
type _Line = Annotated[int, Field(ge=1)]


class DiagramGenerator(StrictModel):
    """The model that proposed the grounded spec; the host rendered the Mermaid."""

    id: Literal["model"] = "model"
    version: Literal[1] = 1
    model: str | None


class SequenceDiagram(StrictModel):
    """A grounded sequence diagram the host rendered from surviving elements; the model never writes Mermaid."""

    kind: Literal["sequence"] = "sequence"
    mermaid: Annotated[str, Field(min_length=1, max_length=DIAGRAM_MERMAID_MAX_CHARS)]
    generator: DiagramGenerator


class UnavailableDiagram(StrictModel):
    kind: Literal["unavailable"] = "unavailable"
    reason: Literal["not_requested", "not_eligible", "ungrounded", "incomplete_review", "generation_failed"]


type DiagramResult = Annotated[SequenceDiagram | UnavailableDiagram, Field(discriminator="kind")]


class Location(StrictModel):
    file: RepoPath
    line: _Line


class Citation(Location):
    symbol: Annotated[str, Field(max_length=200)]


class Participant(StrictModel):
    name: _Name
    kind: Literal["internal", "external"]
    files: Annotated[list[RepoPath], Field(max_length=16)]


class Message(StrictModel):
    sender: _Name
    receiver: _Name
    label: _Text
    kind: Literal["call", "reply", "self"]
    evidence: Citation


class Branch(StrictModel):
    condition: _Text
    evidence: Location
    messages: Annotated[list[Annotated[int, Field(ge=0)]], Field(max_length=96)]


class Block(StrictModel):
    kind: Literal["alt", "opt", "loop"]
    branches: Annotated[list[Branch], Field(min_length=1, max_length=8)]


class SequenceSpec(StrictModel):
    """The model's proposal; the host grounds every element before anything is rendered."""

    participants: Annotated[list[Participant], Field(max_length=32)]
    messages: Annotated[list[Message], Field(max_length=96)]
    blocks: Annotated[list[Block], Field(max_length=16)]


class SourceReader(Protocol):
    def read(self, path: str) -> bytes | None:
        """A regular UTF-8 head-tree file's bytes, or ``None`` when it is absent, binary, too large or invalid."""


@dataclass
class CapturedHead:
    """The captured review's head tree, read from its inert Git storage, never the live checkout."""

    captured: IsolatedRepo
    _cache: dict[str, bytes | None] = field(default_factory=dict)

    def read(self, path: str) -> bytes | None:
        if path not in self._cache:
            try:  # An invalid selector is a missing file; a storage failure fails the stage, never the evidence.
                found = self.captured.read("new", path)
            except FrozenSourceRejected:
                found = None
            self._cache[path] = found.content if isinstance(found, TextSource) else None
        return self._cache[path]


@dataclass(frozen=True)
class Rejection:
    element: Literal["participant", "message", "branch"]
    ref: str
    reason: str


@dataclass(frozen=True)
class Grounding:
    """The pruned, capped spec; render it only when ``omitted`` (the floor's reasons) is empty."""

    spec: SequenceSpec
    rejected: list[Rejection]
    omitted: list[str]


def code_files(hunks: Mapping[str, list[tuple[int, int]]]) -> list[str]:
    """Changed head-side non-test files in a language whose definitions the host can index."""
    return sorted(path for path, ranges in hunks.items()
                  if ranges and PurePosixPath(path).suffix in LANGUAGE_BY_SUFFIX and not is_test_path(path))


def module_of(path: str) -> str:
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 else "."


def eligible(files: list[str], graph: Mapping[str, set[str]]) -> bool:
    """Enough changed code across enough top-level modules, joined by at least one changed cross-module import."""
    modules = {path: module_of(path) for path in files}
    crossing = any(modules.get(target, modules[source]) != modules[source]
                   for source, targets in graph.items() if source in modules for target in targets)
    return len(files) >= MIN_CODE_FILES and len(set(modules.values())) >= MIN_MODULES and crossing


def _token_on(text: str, symbol: str) -> bool:
    """Whether *symbol* occurs at word boundaries; lookarounds bound symbols such as ``panic!``."""
    return bool(symbol) and re.search(rf"(?<!\w){re.escape(symbol)}(?!\w)", text) is not None


def _in_ranges(ranges: Iterable[tuple[int, int]], line: int) -> bool:
    return any(start <= line <= end for start, end in ranges)


class Grounder:
    """Checks each element against head-tree evidence and changed hunks, then prunes, caps and floor-tests."""

    def __init__(self, reader: SourceReader, hunks: Mapping[str, list[tuple[int, int]]]) -> None:
        self.reader, self.hunks = reader, hunks
        self._lines: dict[str, list[str] | None] = {}
        self._definitions: dict[str, list[Definition] | None] = {}

    def lines(self, path: str) -> list[str] | None:
        if path not in self._lines:
            data = self.reader.read(path)
            # LF only, as Git hunks and tree-sitter rows count lines; splitlines() would also split on CR or FF.
            text = None if data is None else data.decode("utf-8", errors="replace").removesuffix("\n")
            self._lines[path] = None if text is None else text.split("\n")
        return self._lines[path]

    def text(self, path: str, line: int) -> str:
        rows = self.lines(path) or []
        return rows[line - 1] if 1 <= line <= len(rows) else ""

    def definitions(self, path: str) -> list[Definition] | None:
        """The file's definitions, or ``None`` when its language cannot be indexed."""
        if path not in self._definitions:
            data = self.reader.read(path)
            index = None if data is None else index_for_path(path, data)
            self._definitions[path] = None if index is None else index.definitions
        return self._definitions[path]

    def locate(self, where: Location) -> str | None:
        """The reason a citation does not exist at head, checked path, then line range."""
        rows = self.lines(where.file)
        if rows is None:
            return "FILE_MISSING"
        return None if where.line <= len(rows) else "LINE_OUT_OF_RANGE"

    def defined_in(self, symbol: str, files: list[str]) -> bool:
        """A definition of *symbol* in *files*; only an unindexable file may prove it with a token."""
        for path in files:
            found = self.definitions(path)
            if found is None and any(_token_on(row, symbol) for row in self.lines(path) or []):
                return True
            if found is not None and any(item.name == symbol for item in found):
                return True
        return False

    def encloses(self, symbol: str, path: str, line: int) -> bool:
        """Whether the innermost definition around *line* is named *symbol*."""
        around = [item for item in self.definitions(path) or [] if item.line <= line <= item.end_line]
        return bool(around) and min(around, key=lambda item: item.end_line - item.line).name == symbol

    def snap(self, path: str, line: int, symbol: str) -> int | None:
        """The cited line when *symbol* is on it, else the nearest line within three that holds it."""
        for candidate in (line, *(line + offset for offset in _SNAP_OFFSETS)):
            if _token_on(self.text(path, candidate), symbol):
                return candidate
        return None

    def ground(self, spec: SequenceSpec) -> Grounding:
        return _Pass(self, spec).run()


@dataclass
class _Pass:
    """One grounding pass over one proposal."""

    g: Grounder
    spec: SequenceSpec
    rejected: list[Rejection] = field(default_factory=list)
    accepted: dict[str, Participant] = field(default_factory=dict)
    kept: dict[int, Message] = field(default_factory=dict)
    changed: set[int] = field(default_factory=set)

    def run(self) -> Grounding:
        later = {message.sender for message in self.spec.messages[1:]}
        for participant in self.spec.participants:
            if (reason := self._participant(participant, later)) is not None:
                self.rejected.append(Rejection("participant", participant.name, reason))
            else:
                self.accepted[participant.name] = participant
        for index, message in enumerate(self.spec.messages):
            reason, grounded = self._message(index, message)
            if reason is not None:
                self.rejected.append(Rejection("message", str(index), reason))
            else:
                self.kept[index] = grounded
        blocks = [kept for b, block in enumerate(self.spec.blocks) if (kept := self._block(b, block)) is not None]
        return self._assemble(blocks)

    def _participant(self, participant: Participant, later: set[str]) -> str | None:
        files = [strip_dot_slash(path) for path in participant.files]
        if participant.name in self.accepted:
            return "DUPLICATE_PARTICIPANT"
        if participant.kind == "external":
            return "EXTERNAL_MISUSED" if files or participant.name in later else None
        if not files:
            return "PARTICIPANT_NO_FILES"
        return None if all(self.g.lines(path) is not None for path in files) else "PARTICIPANT_FILE_MISSING"

    def _sources(self, message: Message) -> list[str]:
        """The sender's files; an external sender (only the entrypoint survives) cites its receiver's handler."""
        sender = self.accepted[message.sender]
        owner = self.accepted[message.receiver] if sender.kind == "external" else sender
        return [strip_dot_slash(path) for path in owner.files]

    def _message(self, index: int, message: Message) -> tuple[str | None, Message]:
        cited = message.evidence.model_copy(update={"file": strip_dot_slash(message.evidence.file)})
        reason = self._endpoints(message, cited)
        if reason is None:
            reason, cited = self._reply(index, message, cited) if message.kind == "reply" else self._call(message,
                                                                                                       cited)
        if reason is None and _in_ranges(self.g.hunks.get(cited.file, []), cited.line):
            self.changed.add(index)
        return reason, message.model_copy(update={"evidence": cited})

    def _endpoints(self, message: Message, cited: Citation) -> str | None:
        """An unknown endpoint fails where its evidence cannot live (sender) or its callee cannot (receiver)."""
        if message.sender not in self.accepted:
            return "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT"
        if message.receiver not in self.accepted:
            return "CALLEE_NOT_DEFINED_IN_TARGET"
        if (reason := self.g.locate(cited)) is not None:
            return reason
        return None if cited.file in self._sources(message) else "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT"

    def _call(self, message: Message, cited: Citation) -> tuple[str | None, Citation]:
        """The symbol on (or snapped to) the line; an internal receiver must define it, an external one is a token."""
        line = self.g.snap(cited.file, cited.line, cited.symbol)
        if line is None:
            return "SYMBOL_NOT_ON_LINE", cited
        cited = cited.model_copy(update={"line": line})
        target = self.accepted[message.receiver]
        proven = target.kind == "external" or self.g.defined_in(
            cited.symbol, [strip_dot_slash(path) for path in target.files])
        return None if proven else "CALLEE_NOT_DEFINED_IN_TARGET", cited

    def _reply(self, index: int, message: Message, cited: Citation) -> tuple[str | None, Citation]:
        previous = self.kept.get(index - 1)
        if previous is None or previous.kind != "call" or (previous.sender, previous.receiver) != (
                message.receiver, message.sender):
            return "REPLY_NOT_PRECEDED_BY_CALL", cited
        if not _RETURN.match(self.g.text(cited.file, cited.line)):
            return "NOT_A_REPLY_STATEMENT", cited
        enclosed = self.g.encloses(cited.symbol, cited.file, cited.line)
        return None if enclosed else "REPLY_NOT_IN_ENCLOSING_FUNCTION", cited

    def _block(self, b: int, block: Block) -> Block | None:
        """The block's grounded branches, or ``None`` when none survives."""
        branches = []
        for index, branch in enumerate(block.branches):
            cited = branch.evidence.model_copy(update={"file": strip_dot_slash(branch.evidence.file)})
            reason = self.g.locate(cited) or (None if branch.condition.strip() and _BRANCH.match(
                self.g.text(cited.file, cited.line)) else "NOT_A_BRANCH_STATEMENT")
            if reason is not None:
                self.rejected.append(Rejection("branch", f"b{b}.{index}", reason))
            else:
                branches.append(branch.model_copy(update={"evidence": cited}))
        return block.model_copy(update={"branches": branches}) if branches else None

    def _assemble(self, blocks: list[Block]) -> Grounding:
        # Messages in order admit their participants until the cap; a message needing one more is dropped.
        indices, drawn = list[int](), set[str]()
        for index, message in self.kept.items():
            ends = {message.sender, message.receiver}
            if len(indices) < MAX_MESSAGES and len(drawn | ends) <= MAX_PARTICIPANTS:
                indices.append(index)
                drawn |= ends
        participants = [p for name, p in self.accepted.items() if name in drawn]
        position = {index: new for new, index in enumerate(indices)}
        spec = SequenceSpec(participants=participants, messages=[self.kept[i] for i in indices],
                            blocks=_remap(blocks, position)[:MAX_BLOCKS])
        floor = (("TOO_FEW_MESSAGES", len(indices) < MIN_MESSAGES),
                 ("TOO_FEW_PARTICIPANTS", len(participants) < MIN_PARTICIPANTS),
                 ("NO_CHANGED_INTERACTION", not self.changed.intersection(indices)))
        return Grounding(spec, self.rejected, [reason for reason, failed in floor if failed])


def _remap(blocks: list[Block], position: Mapping[int, int]) -> list[Block]:
    """Surviving message positions; an ``alt`` needs two non-empty branches, ``opt``/``loop`` keep the first.

    A block wraps one run of consecutive messages, branch after branch, that no earlier block wraps; any other
    shape renders flat.
    """
    result, claimed = [], set[int]()
    for block in blocks:
        branches = [branch.model_copy(update={"messages": sorted(set(moved))}) for branch in block.branches
                    if (moved := [position[i] for i in branch.messages if i in position])]
        branches = branches if block.kind == "alt" else branches[:1]
        run = [index for branch in branches for index in branch.messages]
        if (len(branches) >= (2 if block.kind == "alt" else 1) and run == list(range(run[0], run[0] + len(run)))
                and claimed.isdisjoint(run)):  # A message an earlier block wraps cannot open a later one.
            result.append(block.model_copy(update={"branches": branches}))
            claimed.update(run)
    return result


def sanitize_label(raw: str, cap: int) -> str:
    """Redacted printable text without Mermaid syntax, whitespace folded and capped before escaping, never empty."""
    text = "".join(ch for ch in redact_text(raw) if ch.isprintable() or ch.isspace())
    for char in _DROPPED:
        text = text.replace(char, "")
    while "%%" in text:  # Drops can join two percent signs into a comment opener.
        text = text.replace("%%", "")
    text = " ".join(text.split())[:cap].rstrip()
    for source, escaped in _ESCAPES:
        text = text.replace(source, escaped)
    return text or "unlabeled"


def render_sequence(spec: SequenceSpec) -> str:
    """Mermaid in proposal order; the first block branch to claim a message wraps it."""
    ids = {p.name: f"P{i + 1}" for i, p in enumerate(spec.participants)}
    lines = ["sequenceDiagram", *(f"    participant {ids[p.name]} as {sanitize_label(p.name, _PARTICIPANT_LABEL)}"
                                  for p in spec.participants)]
    owner: dict[int, tuple[int, int]] = {}
    for position, branch_of in ((i, (b, r)) for b, block in enumerate(spec.blocks)
                                for r, branch in enumerate(block.branches) for i in branch.messages):
        owner.setdefault(position, branch_of)
    current: tuple[int, int] | None = None
    for index, message in enumerate(spec.messages):
        claim = owner.get(index)
        lines.extend(_transition(spec, current, claim))
        current = claim
        arrow = "-->>" if message.kind == "reply" else "->>"
        lines.append(f"{'    ' if claim is None else '        '}{ids[message.sender]}{arrow}{ids[message.receiver]}: "
                     f"{sanitize_label(message.label, _MESSAGE_LABEL)}")
    lines.extend(["    end"] if current is not None else [])
    mermaid = "\n".join(lines)
    if len(mermaid) > DIAGRAM_MERMAID_MAX_CHARS:
        raise ValueError(f"rendered diagram exceeds {DIAGRAM_MERMAID_MAX_CHARS} characters")
    return mermaid


def _transition(spec: SequenceSpec, current: tuple[int, int] | None, claim: tuple[int, int] | None) -> list[str]:
    """Close, open or switch the wrapping block; ``else`` continues only an ``alt``."""
    if claim == current:
        return []
    if claim is None:
        return ["    end"]
    block = spec.blocks[claim[0]]
    condition = sanitize_label(block.branches[claim[1]].condition, _MESSAGE_LABEL)
    if current is not None and current[0] == claim[0] and block.kind == "alt":
        return [f"    else {condition}"]
    return [*(["    end"] if current is not None else []), f"    {block.kind} {condition}"]
