"""Opt-in host lock analysis of changed SQL migrations, passed via ``Hooks.precompiled_analyzers`` (#2137).

PostgreSQL semantics. A migration file runs as one transaction (golang-migrate's multi-statement exec, Flyway,
goose) unless a directive opts out or explicit ``BEGIN``/``COMMIT`` split it. In each transaction the analysis
names ACCESS EXCLUSIVE locks on more than one table, rows rewritten while such a lock is held, and other
repository SQL (string literals in code included) that reaches two of the transaction's tables in the reverse
order, which can deadlock against the migration while the previous build serves traffic. The results are
diagnostics, never findings: reviewers confirm them against the cited captured lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import TYPE_CHECKING

from daydream.committed_review_model import LineRange
from daydream.review_precompiled import (
    PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES,
    PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES,
    PrecompiledContextBlock,
    file_lines,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from daydream.committed_review_model import ReviewTarget
    from daydream.review_stage_inputs import SourceResolver

__all__ = ["migration_lock_context"]

_NAME = r'(?:"[^"]+"|[A-Za-z_][\w$]*)(?:\.(?:"[^"]+"|[A-Za-z_][\w$]*))?'
_NAMES = rf"(?!CONCURRENTLY\b|IF\b|ONLY\b){_NAME}(?:\s*,\s*{_NAME})*"
_TOKENS = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\$(\w*)\$.*?\$\1\$|;|[^;'\"$/-]+|.", re.S)
_NO_TRANSACTION = re.compile(
    r"\+goose\s+NO\s+TRANSACTION|\+migrate\s+notransaction|flyway:executeInTransaction=false|atlas:txmode\s+none",
    re.I)
_DOWN = re.compile(r"\+(?:goose|migrate)\s+Down\b", re.I)
_BEGIN = re.compile(r"(?:BEGIN|START\s+TRANSACTION)\b(?!\s+ATOMIC)", re.I)
_END = re.compile(r"(?:COMMIT|END|ROLLBACK)\b", re.I)
_ALTER = re.compile(rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_NAME})(.*)", re.I | re.S)
# ALTER TABLE actions PostgreSQL runs under a lock weaker than ACCESS EXCLUSIVE.
_WEAK_ACTION = re.compile(
    r"\s*(?:VALIDATE\s+CONSTRAINT|(?:ENABLE|DISABLE)\s+(?:ALWAYS\s+|REPLICA\s+)?TRIGGER|ADD\s+(?:CONSTRAINT\s+\S+\s+)?"
    r"FOREIGN\s+KEY|(?:ALTER\s+(?:COLUMN\s+)?\S+\s+)?SET\s+STATISTICS|CLUSTER\s+ON|SET\s+WITHOUT\s+CLUSTER|"
    r"ATTACH\s+PARTITION|DETACH\s+PARTITION\s+\S+\s+CONCURRENTLY)\b", re.I)
_EXCLUSIVE = re.compile(rf"(?:DROP\s+TABLE|TRUNCATE(?:\s+TABLE)?|VACUUM\s+(?:\(\s*)?FULL\s*\)?|CLUSTER|REFRESH\s+"
                        rf"MATERIALIZED\s+VIEW)\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_NAMES})", re.I)
_LOCK = re.compile(rf"LOCK\s+(?:TABLE\s+)?(?:ONLY\s+)?({_NAMES})(?:\s+IN\s+([A-Z\s]+?)\s+MODE)?", re.I)
_WRITE = re.compile(rf"\b(?:UPDATE|DELETE\s+FROM|MERGE\s+INTO|INSERT\s+INTO)\s+(?:ONLY\s+)?({_NAME})", re.I)
_READ = re.compile(rf"\b(?:FROM|JOIN|USING|REFERENCES)\s+(?:ONLY\s+)?({_NAME})(?!\s*\()", re.I)
_VALUES_ONLY = re.compile(r"INSERT\s+INTO\s+\S+(?:\s*\([^)]*\))?\s+VALUES\b", re.I)
_MIGRATION_PATH = re.compile(r"migrat", re.I)
_CTE = re.compile(r"\b(\w+)\s+AS\s+(?:NOT\s+)?(?:MATERIALIZED\s+)?\(", re.I)
_MAX_PAIRS = 12
_MAX_FILES_PER_PAIR = 40
_MAX_FILE_BYTES = 512 * 1024
_MAX_REVERSALS = 6
_MAX_SPAN_LINES = 40


@dataclass(frozen=True)
class _Statement:
    sql: str
    start: int
    end: int


@dataclass(frozen=True)
class _Touch:
    table: str
    line: int
    exclusive: bool
    write: bool


@dataclass(frozen=True)
class _Reversal:
    first: str
    second: str
    path: str
    lines: LineRange
    body: str


def _table(name: str) -> str:
    return name.rsplit(".", 1)[-1].strip('"').lower()


def _tables(names: str) -> list[str]:
    return [_table(name) for name in re.findall(_NAME, names)]


def _clean(text: str) -> tuple[str, bool]:
    """The up-migration with comments and literals blanked (offsets kept), and whether it opts out of a transaction."""
    out: list[str] = []
    autocommit = False
    for token in _TOKENS.finditer(text):
        value = token[0]
        comment = value.startswith(("--", "/*"))
        if comment and _DOWN.search(value):
            break
        autocommit = autocommit or (comment and _NO_TRANSACTION.search(value) is not None)
        out.append(re.sub(r"[^\n]", " ", value) if comment or value.startswith(("'", "$")) else value)
    return "".join(out), autocommit


def _statements(clean: str) -> list[_Statement]:
    found: list[_Statement] = []
    offset = 0
    for chunk in clean.split(";"):
        if sql := " ".join(chunk.split()):
            first, last = offset + len(chunk) - len(chunk.lstrip()), offset + len(chunk.rstrip())
            found.append(_Statement(sql, clean.count("\n", 0, first) + 1, clean.count("\n", 0, last) + 1))
        offset += len(chunk) + 1
    return found


def _transactions(text: str) -> list[list[_Statement]]:
    """Statements grouped by the transaction they run in."""
    clean, autocommit = _clean(text)
    found = _statements(clean)
    if autocommit:
        return [[statement] for statement in found]
    groups: list[list[_Statement]] = [[]]
    for statement in found:
        if _BEGIN.match(statement.sql) or _END.match(statement.sql):
            groups.append([])
        else:
            groups[-1].append(statement)
    return [group for group in groups if group]


def _heavy(statement: _Statement) -> list[tuple[int, _Touch]]:
    """Tables a DDL or LOCK statement locks, with their ACCESS EXCLUSIVE classification."""
    sql, line = statement.sql, statement.start
    if alter := _ALTER.match(sql):
        actions = [action for action in re.split(r",(?![^()]*\))", alter[2]) if action.strip()]
        weak = bool(actions) and all(_WEAK_ACTION.match(action) for action in actions)
        return [(alter.start(1), _Touch(_table(alter[1]), line, exclusive=not weak, write=False))]
    if exclusive := _EXCLUSIVE.match(sql):
        return [(exclusive.start(1), _Touch(name, line, exclusive=True, write=False)) for name in _tables(exclusive[1])]
    if lock := _LOCK.match(sql):
        heavy = lock[2] is None or " ".join(lock[2].upper().split()) == "ACCESS EXCLUSIVE"
        return [(lock.start(1), _Touch(name, line, exclusive=heavy, write=False)) for name in _tables(lock[1])]
    return []


def _touches(statement: _Statement) -> list[_Touch]:
    """Tables a statement locks, in text order: ACCESS EXCLUSIVE, row writes, then plain reads."""
    sql, line = statement.sql, statement.start
    values_only = _VALUES_ONLY.match(sql) is not None
    found = [*_heavy(statement),
             *((match.start(1), _Touch(_table(match[1]), line, exclusive=False, write=not values_only))
               for match in _WRITE.finditer(sql)),
             *((match.start(1), _Touch(_table(match[1]), line, exclusive=False, write=False))
               for match in _READ.finditer(sql))]
    ctes = {name.lower() for name in _CTE.findall(sql)}
    return [touch for _, touch in sorted(found, key=lambda item: item[0]) if touch.table not in ctes]


def _held(held: dict[str, int]) -> str:
    return ", ".join(f"{name} (line {at})" for name, at in held.items())


def _rewrite(touch: _Touch, held: dict[str, int]) -> str:
    if touch.table in held:
        return (f"line {touch.line} rewrites rows of {touch.table} while ACCESS EXCLUSIVE is held on {touch.table} "
                f"since line {held[touch.table]}: every read and write of it waits for the whole backfill.")
    return (f"line {touch.line} rewrites rows of {touch.table} while ACCESS EXCLUSIVE is held on {_held(held)}: "
            "every read and write of those tables waits for the whole backfill.")


def _hazards(group: Sequence[_Statement]) -> tuple[list[str], list[tuple[str, str]]]:
    """Lock hazards in one transaction and its (first, second) lock-order pairs of strongly locked tables."""
    held: dict[str, int] = {}
    notes: list[str] = []
    strong: dict[str, bool] = {}
    for touch in (touch for statement in group for touch in _touches(statement)):
        if touch.write and held:
            notes.append(_rewrite(touch, held))
        if touch.exclusive:
            held.setdefault(touch.table, touch.line)
        if touch.exclusive or touch.write:
            strong[touch.table] = strong.get(touch.table, False) or touch.exclusive
    if len(held) > 1:
        notes.insert(0, f"ACCESS EXCLUSIVE on {_held(held)}: one transaction holds {len(held)} heavy locks until it "
                        "commits.")
    order = list(strong)
    return notes, [(first, second) for index, first in enumerate(order) for second in order[index + 1:]
                   if strong[first] or strong[second]]


def _reference(name: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:FROM|JOIN|UPDATE|INTO)\s+(?:ONLY\s+)?(?:\w+\.)?\"?{re.escape(name)}\"?(?![\w$])", re.I)


def _reversal(text: str, path: str, pair: tuple[str, str]) -> _Reversal | None:
    """The first span where ``pair[1]`` is reached and then ``pair[0]``, within a bounded number of lines."""
    first, second = pair
    refs = sorted((match.start(), name) for name in pair for match in _reference(name).finditer(text))
    for (start, before), (end, after) in pairwise(refs):
        low, high = text.count("\n", 0, start) + 1, text.count("\n", 0, end) + 1
        if (before, after) == (second, first) and high - low < _MAX_SPAN_LINES:
            body = "\n".join(file_lines(text)[low - 1:high])
            fits = len(body.encode()) <= PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES
            return _Reversal(first, second, path, LineRange(start=low, end=high), body) if fits else None
    return None


def _reversals(resolver: SourceResolver, pair: tuple[str, str], skip: frozenset[str]) -> Iterator[_Reversal]:
    """Repository SQL outside migrations that reaches the pair's tables in the reverse order."""
    for path in resolver.files_with_all("new", list(pair))[:_MAX_FILES_PER_PAIR]:
        text = None if path in skip or _MIGRATION_PATH.search(path) else resolver.read_utf8("new", path)
        if text is not None and len(text.encode()) <= _MAX_FILE_BYTES and (found := _reversal(text, path, pair)):
            yield found


def _diagnostic(group: Sequence[_Statement], notes: Sequence[str], reversals: Sequence[_Reversal]) -> str:
    lines = [f"Host SQL lock analysis (PostgreSQL): lines {group[0].start}-{group[-1].end} run as one transaction.",
             *(f"- {note}" for note in notes),
             *(f"- {item.path}:{item.lines.start}-{item.lines.end} reaches {item.second} before {item.first}, the "
               f"reverse of this transaction; run while that code serves traffic, the two can deadlock."
               for item in reversals),
             "Confirm against the cited lines. Safe migrations take one heavy lock per transaction and backfill "
             "in separate batched transactions."]
    body = "\n".join(lines)
    while len(body.encode()) > PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES:
        lines.pop(-2)
        body = "\n".join(lines)
    return body


def migration_lock_context(targets: Sequence[ReviewTarget], resolver: SourceResolver) -> list[PrecompiledContextBlock]:
    """Diagnostics for every hazardous transaction of a changed ``.sql`` file, plus the reversed SQL they cite."""
    files = sorted({target.file for target in targets if target.file.lower().endswith(".sql")
                    and not target.file.lower().endswith(".down.sql")})
    skip = frozenset(files)
    reversed_sql = cache(lambda pair: list(_reversals(resolver, pair, skip)))
    blocks: list[PrecompiledContextBlock] = []
    for path in files:
        text = resolver.read_utf8("new", path)
        if text is None:
            continue
        owner = next(target.target_id for target in targets if target.file == path)
        for group in _transactions(text):
            notes, pairs = _hazards(group)
            reversals = [item for pair in pairs[:_MAX_PAIRS] for item in reversed_sql(pair)][:_MAX_REVERSALS]
            if not notes and not reversals:
                continue
            span = LineRange(start=group[0].start, end=group[-1].end)
            blocks.append(PrecompiledContextBlock(kind="diagnostic", path=path, side="new", source_range=span,
                                                  target_id=owner, label="Migration lock hazards",
                                                  body=_diagnostic(group, notes, reversals)))
            blocks += [PrecompiledContextBlock(kind="context", path=item.path, side="new", source_range=item.lines,
                                               target_id=owner, body=item.body,
                                               label=f"SQL reaching {item.second} before {item.first}")
                       for item in reversals]
    return blocks
