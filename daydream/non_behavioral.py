"""Deterministic, fail-closed host pre-skip for provably non-behavioral review targets.

A target is pre-skipped only when every diff block for its file is an in-place regular
non-executable UTF-8 text modification (mode 100644, no renames, copies, adds, deletes,
mode changes, binary patches, or NUL bytes) outside hard-denied paths and matches one of
four explicit categories: lockfile, snapshot, allowlisted documentation (standard repo
doc files or ``docs/`` / ``doc/`` ``.md``/``.rst`` files excluding test paths,
dot-prefixed directories, and the reserved agent/skill/rules/prompt/system/fixture/
testdata/snapshot/golden/mock/template directories and stem prefixes below), or
tree-sitter AST-equivalent formatting/comment-only source edits. Any error or ambiguity
fails closed.
"""

from __future__ import annotations

import re
from itertools import takewhile
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from daydream.committed_review_model import MAX_REFS, HostNonBehavioralDecision, NonBehavioralCategory, SourceRef
from daydream.diff_parser import iter_diff_blocks, unquote_git_path
from daydream.git.models import GitError, TextSource
from daydream.repository_paths import is_test_path, path_is_hard_denied
from daydream.review_stage_inputs import SourceResolver, _UnfrozenWorktree
from daydream.tree_sitter_index import LANGUAGE_BY_SUFFIX, file_index

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from tree_sitter import Node

    from daydream.committed_review_model import ReviewTarget, Side
    from daydream.review_result import AnalyzedSubject
    from daydream.review_stage_inputs import StageInputs

type _TreeToken = tuple[str, int | bytes | None]

_COMMENT_NODES = frozenset({"comment", "line_comment", "block_comment"})
# Interior CST nodes whose exact bytes (including internal whitespace/prefixes/escapes) are semantically significant.
_VERBATIM_INTERIOR_NODES = frozenset({"string_content", "format_specifier", "raw_string_literal", "template_chars"})
_PRAGMA_RE = re.compile(
    r"type:\s*\S|pyright:|mypy:|ty:\s*ignore|pylint:|pyre-|flake8:|isort:|fmt:|ruff:|bandit:|vulture:"
    r"|noqa|nosec|nosonar|eslint|biome-ignore|oxlint-disable|prettier-ignore|stylelint-|tslint:"
    r"|nolint|pragma:|coverage:|lcov|gcov|codecov|doctest:",
    re.IGNORECASE,
)
_PYTHON_CODING_RE = re.compile(r"coding[:=]\s*[-\w.]+")
_GO_DIRECTIVE_RE = re.compile(r"^//(?:go:|line\b|export\b|\s*\+build\b)|^/\*line\b")
_GO_MARKERS = ("#cgo", "#include", "#define", "#ifdef", "#pragma")
_JS_DIRECTIVE_RE = re.compile(
    r"(?:^|[\s/*])@[a-z_]|/\*\s*[#@]|///\s*<(?:reference|amd-)|/\*\s*global\b|webpack|istanbul|\bc8\s|\bv8\s",
    re.IGNORECASE,
)
_RUST_DOC_PREFIXES = ("///", "//!", "/*!")

_FORBIDDEN_HEADER_PREFIXES = (
    "rename from ", "rename to ", "copy from ", "copy to ", "new file mode ",
    "deleted file mode ", "old mode ", "new mode ", "Binary files ", "GIT binary patch",
)
_LOCKFILE_NAMES = frozenset({
    "uv.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock", "go.sum",
    "poetry.lock", "Gemfile.lock", "composer.lock", "Pipfile.lock", "bun.lock",
})
_DOC_SUFFIXES = frozenset({".md", ".rst"})
_STANDARD_DOC_NAMES = frozenset({
    "readme.md", "readme.rst", "changelog.md", "changelog.rst", "changes.md", "history.md",
    "contributing.md", "contributing.rst", "code_of_conduct.md", "license.md", "authors.md", "notice.md",
})
_DOC_ROOT_DIRS = frozenset({"docs", "doc"})
_DOC_DENIED_DIRS = frozenset({
    "agent", "agents", "skill", "skills", "rule", "rules", "system", "systems",
    "fixture", "fixtures", "testdata", "test_data", "test-data",
    "snapshot", "snapshots", "golden", "goldens",
    "mock", "mocks", "prompt", "prompts", "template", "templates",
})
_DOC_DENIED_STEM_PREFIXES = (
    "agent", "claude", "gemini", "codex", "copilot", "cursor", "skill",
    "system", "append_system", "prompt", "memory", "soul", "rule", "instructions",
)

_LOCKFILE_REASON = "deterministic lockfile diff (regular non-executable text)"
_SNAPSHOT_REASON = "deterministic test snapshot diff (regular non-executable text)"
_DOC_REASON = "deterministic documentation-only diff (regular non-executable text)"


def _is_language_behavioral_comment(language_id: str, node: Node, text: str) -> bool:
    match language_id:
        case "python":
            return node.start_point[0] <= 1 and (text.startswith("#!") or bool(_PYTHON_CODING_RE.search(text)))
        case "go":
            return (
                (text.startswith("/*") and "\n" in text)
                or bool(_GO_DIRECTIVE_RE.search(text))
                or any(marker in text for marker in _GO_MARKERS)
            )
        case "typescript" | "tsx" | "javascript":
            return (
                (text.startswith("/*") and (
                    (text.startswith("/**") and text != "/**/")
                    or any(ch in text for ch in "\n\r\u2028\u2029")
                ))
                or bool(_JS_DIRECTIVE_RE.search(text))
            )
        case "rust":
            return text.startswith(_RUST_DOC_PREFIXES) or (text.startswith("/**") and text != "/**/")
        case _:
            return False


def _is_skippable(language_id: str, node: Node) -> bool:
    if node.type == "line_continuation":
        return True
    if node.type not in _COMMENT_NODES:
        return False
    text = (node.text or b"").decode("utf-8", errors="replace")
    return not (_PRAGMA_RE.search(text) or _is_language_behavioral_comment(language_id, node, text))


def _is_verbatim(language_id: str, node: Node) -> bool:
    """True when *node*'s raw source bytes must match verbatim (leaves, comments, literals, Python debug f-strings)."""
    if node.type in _COMMENT_NODES or node.type in _VERBATIM_INTERIOR_NODES or not node.children:
        return True
    return language_id == "python" and node.type == "interpolation" and any(c.type == "=" for c in node.children)


def _interior_gaps(source: bytes, node: Node) -> list[_TreeToken]:
    """Capture any non-whitespace source bytes inside *node* outside its children's byte spans."""
    gaps: list[_TreeToken] = []
    cursor = node.start_byte
    for child in node.children:
        if child.start_byte > cursor and (piece := source[cursor:child.start_byte].strip()):
            gaps.append(("_gap", piece))
        cursor = max(cursor, child.end_byte)
    if node.end_byte > cursor and (piece := source[cursor:node.end_byte].strip()):
        gaps.append(("_gap", piece))
    return gaps


def _tree_signature(language_id: str, source: bytes, root: Node) -> list[_TreeToken]:
    """Iteratively compute a shape- and byte-preserving canonical CST signature without recursion."""
    tokens: list[_TreeToken] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node is not root and _is_verbatim(language_id, node):
            tokens.append((node.type, node.text))
            continue
        kept = [child for child in node.children if not _is_skippable(language_id, child)]
        tokens.append((node.type, len(kept)))
        tokens.extend(_interior_gaps(source, node))
        stack.extend(reversed(kept))
    return tokens


def is_ast_equivalent(language_id: str, old_bytes: bytes, new_bytes: bytes) -> bool:
    """Return True iff both blobs parse cleanly as *language_id* with identical canonical CST signatures."""
    if b"\x00" in old_bytes or b"\x00" in new_bytes:
        return False
    old_index = file_index(language_id, old_bytes)
    new_index = file_index(language_id, new_bytes)
    if old_index is None or new_index is None:
        return False
    old_root, new_root = old_index.tree.root_node, new_index.tree.root_node
    has_error = (old_index.has_error or new_index.has_error
                 if language_id in {"typescript", "tsx", "javascript"}
                 else old_root.has_error or new_root.has_error)
    if has_error:
        return False
    # Go cgo compiles comments immediately before ``import "C"`` as C code; never strip comments in cgo files.
    if language_id == "go" and ("C" in old_index.imports or "C" in new_index.imports):
        return False
    return _tree_signature(language_id, old_bytes, old_root) == _tree_signature(language_id, new_bytes, new_root)


def _decode_header_path(raw: str) -> str | None:
    try:
        return unquote_git_path(raw.rstrip("\t"))
    except (ValueError, UnicodeDecodeError):
        return None


def _block_is_plain_modification(path: str, block: str) -> bool:
    """True iff *block*'s diff headers prove an in-place text edit of exact *path* without metadata changes."""
    headers = list(takewhile(lambda line: not line.startswith("@@"), block.split("\n")))
    if any(line.startswith(_FORBIDDEN_HEADER_PREFIXES) for line in headers):
        return False
    minus = [_decode_header_path(line[4:]) for line in headers if line.startswith("--- ")]
    plus = [_decode_header_path(line[4:]) for line in headers if line.startswith("+++ ")]
    return minus == [f"a/{path}"] and plus == [f"b/{path}"]


def _is_allowed_doc(path: str, posix: PurePosixPath) -> bool:
    if posix.suffix.lower() not in _DOC_SUFFIXES or is_test_path(path):
        return False
    parents = tuple(part.lower() for part in posix.parts[:-1])
    if any(part.startswith(".") or part.strip("_") in _DOC_DENIED_DIRS for part in parents):
        return False
    if posix.name.lower() in _STANDARD_DOC_NAMES:
        return True
    return (
        bool(parents)
        and parents[0] in _DOC_ROOT_DIRS
        and not posix.stem.lower().startswith(_DOC_DENIED_STEM_PREFIXES)
    )


def _static_category(path: str) -> tuple[NonBehavioralCategory, str] | None:
    posix = PurePosixPath(path)
    if posix.name in _LOCKFILE_NAMES:
        return "lockfile", _LOCKFILE_REASON
    if posix.suffix.lower() == ".snap":
        return "snapshot", _SNAPSHOT_REASON
    if _is_allowed_doc(path, posix):
        return "documentation", _DOC_REASON
    return None


def _read_regular_text(resolver: SourceResolver, side: Side, path: str) -> TextSource | None:
    try:
        blob = resolver.read_captured(side, path)
    except (_UnfrozenWorktree, GitError, OSError):
        return None
    if not isinstance(blob, TextSource) or blob.mode != "100644" or b"\x00" in blob.content:
        return None
    return blob


def _classify_file(
    path: str, targets: Sequence[ReviewTarget], blocks: Sequence[str], resolver: SourceResolver,
) -> tuple[NonBehavioralCategory, str] | None:
    if any(target.binary for target in targets) or path_is_hard_denied(path):
        return None
    static = _static_category(path)
    lang = LANGUAGE_BY_SUFFIX.get(PurePosixPath(path).suffix) if static is None else None
    if (static is None and lang is None) or not blocks or not all(
        _block_is_plain_modification(path, block) for block in blocks
    ):
        return None
    old_blob = _read_regular_text(resolver, "old", path)
    new_blob = None if old_blob is None else _read_regular_text(resolver, "new", path)
    if old_blob is None or new_blob is None:
        return None
    if static is not None:
        return static
    return (
        ("ast_equivalent", f"deterministic AST-equivalent {lang} diff (formatting/comments only)")
        if lang is not None and is_ast_equivalent(lang, old_blob.content, new_blob.content)
        else None
    )


def detect_non_behavioral_targets(
    inputs: StageInputs, root: Path, subject: AnalyzedSubject, worktree_snapshot: str | None = None,
) -> dict[str, HostNonBehavioralDecision]:
    """Return host pre-skip decisions for every provably non-behavioral target; fails closed on any doubt."""
    by_file: dict[str, list[ReviewTarget]] = {}
    for target in inputs.targets:
        by_file.setdefault(target.file, []).append(target)
    if not by_file:
        return {}
    blocks_by_file: dict[str, list[str]] = {}
    for path, block in iter_diff_blocks(inputs.text):
        if path in by_file:
            blocks_by_file.setdefault(path, []).append(block)
    resolver = SourceResolver(subject, root, {}, captured=inputs.captured, worktree_snapshot=worktree_snapshot)
    decisions: dict[str, HostNonBehavioralDecision] = {}
    for path, targets in by_file.items():
        if (verdict := _classify_file(path, targets, blocks_by_file.get(path, ()), resolver)) is None:
            continue
        category, reason = verdict
        for target in targets:
            refs: list[SourceRef] = list(target.source_options[:MAX_REFS])
            decisions[target.target_id] = HostNonBehavioralDecision(
                category=category, reason=reason, evidence_refs=refs,
            )
    return decisions
