"""Dependency-neutral prompt-size and sanctioned-input policy."""

from __future__ import annotations

import codecs
import errno
import hashlib
import os
import stat
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence, assert_never

from daydream.artifacts.models import ArtifactVisibilityError
from daydream.backends import Backend, InputTransport

# Upper bound for inlined diff text. Above this bound, prompts retain an
# on-disk diff pointer rather than embedding the diff.
INLINE_DIFF_BUDGET_BYTES = 12_288
SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES = INLINE_DIFF_BUDGET_BYTES
STAGED_REVIEW_INLINE_MAX_BYTES = 64 * 1024
SANCTIONED_EXACT_INPUT_MAX_FILES = 512
SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES = 1_048_576
SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES = 8_388_608
# Durable references cost streaming I/O, not model context. Bound that resource
# independently of captured prompt inputs (one required diff per input set).
SANCTIONED_DIFF_REFERENCE_MAX_BYTES = 128 * 1024 * 1024

_SANCTIONED_EXACT_HEADER = "Sanctioned phase inputs (read only these exact files):"
_SANCTIONED_INLINE_HEADER = "Sanctioned phase inputs (captured verbatim):"
_SANCTIONED_INLINE_CLOSE_TAG = "</sanctioned-input>"
_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK

type _Identity = tuple[str, Path, str, int, int, int, int]


class SanctionedInputUnavailable(ArtifactVisibilityError):
    """A declared model input could not be captured without widening access."""


class SanctionedInputTransport(str, Enum):
    """How one immutable sanctioned-input set reaches a backend on one call."""

    EXACT_PATHS = "exact_paths"
    INLINE = "inline"


@dataclass(frozen=True)
class _CapturedFile:
    """One stable UTF-8 regular file bound to the inode revision it was captured from."""

    label: str
    path: Path
    sha256: str
    device: int
    inode: int
    size: int
    mtime_ns: int

    def unchanged(self) -> bool:
        """Whether the path still names the captured revision; host-written files are not re-read."""
        try:
            info = self.path.lstat()
        except OSError:
            return False
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == (
            self.device, self.inode, self.size, self.mtime_ns)


@dataclass(frozen=True)
class ExactPathInput(_CapturedFile):
    """An input the model reads at its exact host path."""


@dataclass(frozen=True)
class DiffPointerInput(_CapturedFile):
    """A durable diff named by path, bounded as streaming I/O rather than prompt bytes."""


@dataclass(frozen=True)
class InlineInput(_CapturedFile):
    """An input whose captured text is embedded verbatim in the prompt."""

    text: str


type PreparedInput = ExactPathInput | InlineInput | DiffPointerInput


@dataclass(frozen=True)
class PreparedSanctionedInputs:
    """Closed inputs bound to one backend, cwd, and access mode."""

    transport: SanctionedInputTransport
    inputs: tuple[PreparedInput, ...]
    backend_identity: Backend
    cwd: Path
    read_only: bool

    def render(self) -> str:
        """Render deterministic path pointers or captured inline bytes."""
        if not self.inputs:
            return ""
        inline = self.transport is SanctionedInputTransport.INLINE
        header = _SANCTIONED_INLINE_HEADER if inline else _SANCTIONED_EXACT_HEADER
        return "\n".join([header, *map(_render_input, self.inputs)])

    def render_prompt(self, prompt: str) -> str:
        """Append sanctioned inputs once, scrubbing inline private paths before comparison.

        Scrub both prompt and captured content, including their common parent: builders
        may mention unsanctioned sibling artifacts under that same private root."""
        rendered = self.render()
        if self.transport is SanctionedInputTransport.INLINE and self.inputs:
            prompt = self._scrub_private_paths(prompt)
            rendered = self._scrub_private_paths(rendered)
        if not rendered or prompt.endswith(rendered):
            return prompt
        return f"{prompt}\n\n{rendered}"

    def _scrub_private_paths(self, text: str) -> str:
        """Replace input paths with labels, then their common parent with a storage marker."""
        for item in self.inputs:
            text = text.replace(str(item.path), f"sanctioned input '{item.label}'")
        common_parent = os.path.commonpath([str(item.path.parent) for item in self.inputs])
        if common_parent and common_parent != os.path.sep:
            text = text.replace(common_parent, "sanctioned artifact storage")
        return text

    def revalidate(self, backend: Backend, cwd: Path, read_only: bool) -> None:
        """Fail closed if call identity, transport, or any captured file revision changed.

        Capture already streamed and hashed each bounded revision, so an unchanged
        (dev, ino, size, mtime_ns) identity is not re-read."""
        if backend is not self.backend_identity:
            raise SanctionedInputUnavailable("sanctioned input backend changed")
        if _canonical_cwd(cwd) != self.cwd or read_only is not self.read_only:
            raise SanctionedInputUnavailable("sanctioned input call mode changed")
        if sanctioned_transport_for(backend, read_only=read_only) is not self.transport:
            raise SanctionedInputUnavailable("sanctioned input transport mode changed before model execution")
        for item in self.inputs:
            if not item.unchanged():
                raise SanctionedInputUnavailable(
                    f"sanctioned input {item.label!r} changed or became unavailable before model execution")


def _render_input(item: PreparedInput) -> str:
    match item:
        case InlineInput():
            return "\n".join([_sanctioned_inline_open_tag(item.label), item.text, _SANCTIONED_INLINE_CLOSE_TAG])
        case ExactPathInput() | DiffPointerInput():
            return f"- {item.label}: {item.path}"
        case _:
            assert_never(item)


def _canonical_cwd(cwd: Path) -> Path:
    try:
        return cwd.resolve(strict=True)
    except OSError as exc:
        raise SanctionedInputUnavailable("sanctioned input cwd is unavailable") from exc


def _transport_allowance(transport: SanctionedInputTransport, aggregate: int) -> tuple[int, bool, str]:
    """Remaining per-item byte allowance under *transport* after *aggregate* bytes."""
    if transport is SanctionedInputTransport.INLINE:
        return max(SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES - aggregate, 0), False, "byte budget"
    remaining = SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES - aggregate
    aggregate_limit = remaining < SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES
    return max(min(SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES, remaining), 0), aggregate_limit, "file byte limit"


def _stream(fd: int, label: str, max_bytes: int, over_limit: str, *, keep_text: bool) -> tuple[str, str]:
    """Hash and strictly decode at most *max_bytes*; return the digest and, if kept, the text."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    parts: list[str] = []
    total = 0
    try:
        while chunk := os.read(fd, min(65_536, max_bytes + 1 - total)):
            total += len(chunk)
            if total > max_bytes:
                raise SanctionedInputUnavailable(over_limit)
            digest.update(chunk)
            text = decoder.decode(chunk)
            if keep_text:
                parts.append(text)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise SanctionedInputUnavailable(f"sanctioned input {label!r} is not valid UTF-8") from exc
    return digest.hexdigest(), "".join(parts)


def _capture(label: str, path: Path, max_bytes: int, over_limit: str, *, keep_text: bool) -> tuple[_Identity, str]:
    """Capture one no-follow regular file; fstat before/after the read binds one immutable revision."""
    lexical = Path(os.path.abspath(path))
    try:
        fd = os.open(lexical, _OPEN_FLAGS)
    except OSError as exc:
        reason = "must be a regular file" if exc.errno == errno.ELOOP else "is unavailable"
        raise SanctionedInputUnavailable(f"sanctioned input {label!r} {reason}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise SanctionedInputUnavailable(f"sanctioned input {label!r} must be a regular file")
        sha256, text = _stream(fd, label, max_bytes, over_limit, keep_text=keep_text)
        after = os.fstat(fd)
    except OSError as exc:
        raise SanctionedInputUnavailable(f"sanctioned input {label!r} is unavailable") from exc
    finally:
        os.close(fd)
    # One fd cannot change device or inode, so size and mtime are the whole check.
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise SanctionedInputUnavailable(f"sanctioned input {label!r} changed while being captured")
    return (label, lexical, sha256, before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns), text


def capture_diff_reference(label: str, path: Path) -> DiffPointerInput:
    """Capture a durable host-written diff the model reaches only by its exact path."""
    limit = f"sanctioned input {label!r} exceeds the durable diff resource limit"
    identity, _ = _capture(label, path, SANCTIONED_DIFF_REFERENCE_MAX_BYTES, limit, keep_text=False)
    return DiffPointerInput(*identity)


def _capture_prompt_input(label: str, path: Path, transport: SanctionedInputTransport, aggregate: int) -> PreparedInput:
    """Capture one input within the transport allowance remaining after *aggregate* bytes."""
    max_bytes, aggregate_limit, limit_name = _transport_allowance(transport, aggregate)
    over_limit = ("sanctioned input aggregate byte limit exceeded" if aggregate_limit
                  else f"sanctioned input {label!r} exceeds the {limit_name}")
    inline = transport is SanctionedInputTransport.INLINE
    identity, text = _capture(label, path, max_bytes, over_limit, keep_text=inline)
    return InlineInput(*identity, text) if inline else ExactPathInput(*identity)


def sanctioned_transport_for(backend: Backend, *, read_only: bool) -> SanctionedInputTransport:
    """Resolve the backend's declared input transport for one call's access mode."""
    match backend.input_transport:
        case InputTransport.INLINE:
            return SanctionedInputTransport.INLINE
        case InputTransport.INLINE_WHEN_READ_ONLY:
            return SanctionedInputTransport.INLINE if read_only else SanctionedInputTransport.EXACT_PATHS
        case InputTransport.EXACT_PATHS | InputTransport.DIFF_REFERENCE:
            return SanctionedInputTransport.EXACT_PATHS
        case unknown:
            assert_never(unknown)


def prepare_sanctioned_inputs(
    backend: Backend,
    cwd: Path,
    inputs: Mapping[str, Path],
    *,
    read_only: bool,
) -> PreparedSanctionedInputs:
    """Capture a closed logical-label mapping for one backend call."""
    canonical_cwd = _canonical_cwd(cwd)
    transport = sanctioned_transport_for(backend, read_only=read_only)
    if transport is SanctionedInputTransport.EXACT_PATHS and len(inputs) > SANCTIONED_EXACT_INPUT_MAX_FILES:
        raise SanctionedInputUnavailable("sanctioned input file count limit exceeded")
    diff_reference = backend.input_transport is InputTransport.DIFF_REFERENCE
    prepared: list[PreparedInput] = []
    aggregate = 0
    for label, path in sorted(inputs.items()):
        if not label or len(label) > 128 or any(ord(c) < 32 or ord(c) == 127 or c in '<>"' for c in label):
            raise SanctionedInputUnavailable("sanctioned input label is invalid")
        if label == "diff" and diff_reference:
            prepared.append(capture_diff_reference(label, path))
            continue
        prepared.append(_capture_prompt_input(label, path, transport, aggregate))
        aggregate += prepared[-1].size
    return PreparedSanctionedInputs(transport, tuple(prepared), backend, canonical_cwd, read_only)


def fits_inline_diff_budget(text: str) -> bool:
    """Whether ``text`` fits the UTF-8 byte budget for an inlined diff."""
    return len(text.encode("utf-8")) <= INLINE_DIFF_BUDGET_BYTES


def _sanctioned_inline_open_tag(label: str) -> str:
    return f'<sanctioned-input label="{label}">'


def inline_section_emitted_bytes(entries: Sequence[tuple[str, int]]) -> int:
    """Count exact UTF-8 bytes for (label, content_bytes) entries, including all wrappers."""
    if not entries:
        return 0
    sizes = [len(_SANCTIONED_INLINE_HEADER.encode("utf-8"))]
    for label, content_bytes in entries:
        sizes.append(len(_sanctioned_inline_open_tag(label).encode("utf-8")))
        sizes.append(content_bytes)
        sizes.append(len(_SANCTIONED_INLINE_CLOSE_TAG.encode("utf-8")))
    return sum(sizes) + max(len(sizes) - 1, 0)


def truncate_utf8_to_budget(text: str, budget_bytes: int, marker: str = "") -> str:
    """Fit text plus marker within a UTF-8 byte budget without splitting characters.

    Keep fitting text unchanged. Oversized markers are also truncated; incomplete
    multibyte suffixes are dropped rather than replaced."""
    marker_bytes = marker.encode("utf-8")
    encoded = text.encode("utf-8")
    if len(encoded) + len(marker_bytes) <= budget_bytes:
        return text
    if len(marker_bytes) >= budget_bytes:
        return marker_bytes[:budget_bytes].decode("utf-8", errors="ignore")
    keep = budget_bytes - len(marker_bytes)
    return encoded[:keep].decode("utf-8", errors="ignore") + marker
