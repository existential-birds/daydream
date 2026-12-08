"""Bounded, cwd-confined fixed-string search over Git's relevant file set.

No rg dependency: the same scanner is the fallback on every supported platform.
This is an investigation convenience, not a backend access-control boundary.
"""

from __future__ import annotations

import argparse
import json
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from daydream.git.models import GitError
from daydream.git.repo import GitRepo

_MAX_FILES = 2000
_MAX_FILE_BYTES = 1024 * 1024
_MAX_TOTAL_BYTES = 16 * 1024 * 1024
_MAX_MATCHES = 100
_MAX_OUTPUT_BYTES = 16384
_SCAN_SECONDS = 5


class Match(TypedDict):
    path: str
    line: int
    text: str


class Expansion(TypedDict):
    paths: list[str]
    reason: str


class SearchResult(TypedDict):
    """Matches, visited scope and explicit incompleteness; never a silent clean result."""

    roots: list[str]
    expansion: Expansion
    enumerated_files: int
    visited_files: list[str]
    bytes_read: int
    matches: list[Match]
    incomplete: list[str]
    skipped_files: int


def _excerpt(line: bytes, needle: bytes) -> str:
    # Normalize invalid UTF-8 before budgeting so replacement characters count.
    position = len(line[:line.find(needle)].decode("utf-8", errors="replace").encode("utf-8"))
    line = line.decode("utf-8", errors="replace").encode("utf-8")
    if len(line) <= 240:
        return line.decode("utf-8")
    start = max(0, position - max(0, (234 - len(needle)) // 2))
    if start <= 3:
        start, end = 0, 237
    elif len(line) - start <= 237:
        start, end = len(line) - 237, len(line)
    else:
        end = start + 234
    text = line[start:end].decode("utf-8", errors="ignore")
    return ("..." if start else "") + text + ("..." if end < len(line) else "")


def _confined(cwd: Path, name: str) -> Path | None:
    """The cwd-relative resolved path, or None when it leaves cwd or names Git metadata."""
    resolved = (cwd / name).resolve()
    if ".git" in Path(name).parts or not resolved.is_relative_to(cwd) or ".git" in resolved.relative_to(cwd).parts:
        return None
    return resolved.relative_to(cwd)


def _relative_root(cwd: Path, value: str) -> str:
    relative = _confined(cwd, value)
    if relative is None:
        raise ValueError(f"search path is outside the working tree or names Git metadata: {value!r}")
    if not (cwd / value).exists():
        raise ValueError(f"search path does not exist: {value!r}")
    return str(relative)


def _read(cwd: Path, name: str, budget: int) -> bytes | None:
    """At most ``budget`` + 1 bytes of a regular file; Git-listed symlinks, deletions and submodules are skipped."""
    path = cwd / name
    if _confined(cwd, name) is None or path.is_symlink():
        return None
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return None
        with path.open("rb") as source:
            return source.read(budget + 1)
    except OSError:
        return None


@dataclass
class _Scan:
    cwd: Path
    needle: bytes
    result: SearchResult
    output_bytes: int = 0

    def run(self, files: list[str]) -> None:
        result, deadline = self.result, time.monotonic() + _SCAN_SECONDS
        for name in files:
            if (limit := self._limit(deadline)) is not None:
                result["incomplete"].append(limit)
                return
            data = _read(self.cwd, name, min(_MAX_FILE_BYTES, _MAX_TOTAL_BYTES - result["bytes_read"]))
            if data is None:
                result["skipped_files"] += 1
                continue
            result["visited_files"].append(name)
            result["bytes_read"] += len(data)
            if len(data) > _MAX_FILE_BYTES or result["bytes_read"] > _MAX_TOTAL_BYTES:
                result["incomplete"].append("per-file/total byte limit")
            chunk = data[:_MAX_FILE_BYTES]
            if b"\x00" not in chunk and not self._collect(name, chunk):
                return

    def _limit(self, deadline: float) -> str | None:
        if time.monotonic() >= deadline:
            return "scan time limit"
        if len(self.result["visited_files"]) >= _MAX_FILES or self.result["bytes_read"] >= _MAX_TOTAL_BYTES:
            return "file/total byte limit"
        return None

    def _collect(self, name: str, data: bytes) -> bool:
        """Record matching lines; False once the match or output budget is spent."""
        for number, line in enumerate(data.splitlines(), 1):
            if self.needle not in line:
                continue
            match = Match(path=name, line=number, text=_excerpt(line, self.needle))
            size = len(json.dumps(match).encode("utf-8"))
            if len(self.result["matches"]) >= _MAX_MATCHES or self.output_bytes + size > _MAX_OUTPUT_BYTES:
                self.result["incomplete"].append("match/output limit")
                return False
            self.result["matches"].append(match)
            self.output_bytes += size
        return True


def search_repository(cwd: Path, pattern: str, roots: list[str], *, expand: list[str], reason: str) -> SearchResult:
    """Return matches, visited scope and explicit incompleteness, never a silent clean result.

    Each Git query has a five-second timeout without retries; ignored files are searched only
    under explicitly named expansion paths.
    """
    cwd = cwd.resolve()
    if not pattern or any(char in pattern for char in "\n\r\x00"):
        raise ValueError("pattern must be a nonempty single-line fixed string")
    if expand and not reason.strip():
        raise ValueError("--expand requires a concrete --reason")
    named = [_relative_root(cwd, value) for value in roots]
    expanded = [_relative_root(cwd, value) for value in expand]
    git = GitRepo(cwd)
    files = list(dict.fromkeys(
        git.search_files(named) + (git.search_files(expanded, include_ignored=True) if expanded else [])))
    result = SearchResult(
        roots=named, expansion=Expansion(paths=expanded, reason=reason if expanded else ""),
        enumerated_files=len(files), visited_files=[], bytes_read=0, matches=[], incomplete=[], skipped_files=0)
    _Scan(cwd, pattern.encode("utf-8"), result).run(files)
    result["incomplete"] = list(dict.fromkeys(result["incomplete"]))
    return result


def handle_search_command(argv: list[str]) -> int:
    """Print bounded JSON evidence; exit 2 on incomplete scope or invalid requests."""
    parser = argparse.ArgumentParser(prog="daydream search", description=__doc__)
    parser.add_argument("pattern", help="fixed string (not a regular expression)")
    parser.add_argument("roots", nargs="+", help="named relevant source roots/files, relative to cwd")
    parser.add_argument("--expand", action="append", default=[], help="named ignored dependency/generated path")
    parser.add_argument("--reason", default="", help="concrete candidate question requiring expansion")
    args = parser.parse_args(argv)
    try:
        result = search_repository(Path.cwd(), args.pattern, args.roots, expand=args.expand, reason=args.reason)
    except (ValueError, OSError, GitError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    # Inventory/visited counts remain observable without dumping an unbounded manifest.
    summary = {key: value for key, value in result.items() if key != "visited_files"}
    print(json.dumps({**summary, "visited_count": len(result["visited_files"])}, ensure_ascii=True))
    return 2 if result["incomplete"] or result["skipped_files"] else 0
