"""Dependency-neutral prompt-size and sanctioned-input policy."""

from __future__ import annotations

import codecs
import errno
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.artifacts.models import ArtifactVisibilityError
from daydream.backends import Backend, InputTransport

if TYPE_CHECKING:
    from collections.abc import Mapping

# Upper bound for the aggregate bytes of sanctioned inputs inlined into one prompt.
SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES = 12_288
STAGED_REVIEW_INLINE_MAX_BYTES = 64 * 1024
SANCTIONED_EXACT_INPUT_MAX_FILES = 512
SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES = 1_048_576
SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES = 8_388_608
# Durable references cost streaming I/O, not model context. Bound that resource
# independently of captured prompt inputs (one required diff per input set).
SANCTIONED_DIFF_REFERENCE_MAX_BYTES = 128 * 1024 * 1024
_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


class SanctionedInputUnavailable(ArtifactVisibilityError):
    """A declared model input could not be captured without widening access."""


@dataclass(frozen=True)
class CapturedInput:
    """One stable UTF-8 regular file bound to the inode revision it was captured from.

    ``text`` holds the verbatim bytes of an inline input; ``None`` means the model reads the exact path.
    """

    label: str
    path: Path
    sha256: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    text: str | None = None

    def unchanged(self) -> bool:
        """Whether the path still names the captured revision; host-written files are not re-read."""
        try:
            info = self.path.lstat()
        except OSError:
            return False
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == (
            self.device, self.inode, self.size, self.mtime_ns)

    def render(self) -> str:
        if self.text is None:
            return f"- {self.label}: {self.path}"
        return f'<sanctioned-input label="{self.label}">\n{self.text}\n</sanctioned-input>'


@dataclass(frozen=True)
class PreparedSanctionedInputs:
    """Closed inputs bound to one backend, cwd, and access mode."""

    inline: bool
    inputs: tuple[CapturedInput, ...]
    backend_identity: Backend
    cwd: Path
    read_only: bool

    def render(self) -> str:
        """Render deterministic path pointers or captured inline bytes."""
        if not self.inputs:
            return ""
        header = "captured verbatim" if self.inline else "read only these exact files"
        return "\n".join([f"Sanctioned phase inputs ({header}):", *(item.render() for item in self.inputs)])

    def render_prompt(self, prompt: str) -> str:
        """Append sanctioned inputs once, scrubbing inline private paths before comparison.

        Scrub both prompt and captured content, including their common parent: builders
        may mention unsanctioned sibling artifacts under that same private root."""
        rendered = self.render()
        if self.inline and self.inputs:
            prompt, rendered = self._scrub_private_paths(prompt), self._scrub_private_paths(rendered)
        return prompt if not rendered or prompt.endswith(rendered) else f"{prompt}\n\n{rendered}"

    def _scrub_private_paths(self, text: str) -> str:
        for item in self.inputs:
            text = text.replace(str(item.path), f"sanctioned input '{item.label}'")
        common_parent = os.path.commonpath([str(item.path.parent) for item in self.inputs])
        if common_parent and common_parent != os.path.sep:
            text = text.replace(common_parent, "sanctioned artifact storage")
        return text

    def revalidate(self, backend: Backend, cwd: Path, *, read_only: bool) -> None:
        """Fail closed if call identity, transport, or any captured file revision changed.

        Capture already streamed and hashed each bounded revision, so an unchanged
        (dev, ino, size, mtime_ns) identity is not re-read."""
        if backend is not self.backend_identity:
            raise SanctionedInputUnavailable("sanctioned input backend changed")
        if _canonical_cwd(cwd) != self.cwd or read_only is not self.read_only:
            raise SanctionedInputUnavailable("sanctioned input call mode changed")
        if sanctioned_inline(backend, read_only=read_only) is not self.inline:
            raise SanctionedInputUnavailable("sanctioned input transport mode changed before model execution")
        for item in self.inputs:
            if not item.unchanged():
                raise SanctionedInputUnavailable(
                    f"sanctioned input {item.label!r} changed or became unavailable before model execution")


def _canonical_cwd(cwd: Path) -> Path:
    try:
        return cwd.resolve(strict=True)
    except OSError as exc:
        raise SanctionedInputUnavailable("sanctioned input cwd is unavailable") from exc


def _stream(fd: int, label: str, max_bytes: int, over_limit: str, *, keep_text: bool) -> tuple[str, str | None]:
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
    return digest.hexdigest(), "".join(parts) if keep_text else None


def _capture(label: str, path: Path, max_bytes: int, over_limit: str, *, keep_text: bool) -> CapturedInput:
    """Capture one no-follow regular file; fstat before/after the read binds one immutable revision."""
    lexical = Path(os.path.abspath(path))  # noqa: PTH100 -- lexical: Path.resolve() would follow symlinks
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
    return CapturedInput(label, lexical, sha256, before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, text)


def capture_diff_reference(label: str, path: Path) -> CapturedInput:
    """Capture a durable host-written diff the model reaches only by its exact path."""
    limit = f"sanctioned input {label!r} exceeds the durable diff resource limit"
    return _capture(label, path, SANCTIONED_DIFF_REFERENCE_MAX_BYTES, limit, keep_text=False)


def _allowance(label: str, aggregate: int, *, inline: bool) -> tuple[int, str]:
    """The byte allowance left for one input after *aggregate* bytes, and its over-limit reason."""
    if inline:
        limit = SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES - aggregate
        return max(limit, 0), f"sanctioned input {label!r} exceeds the byte budget"
    remaining = SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES - aggregate
    if remaining < SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES:
        return max(remaining, 0), "sanctioned input aggregate byte limit exceeded"
    return SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES, f"sanctioned input {label!r} exceeds the file byte limit"


def sanctioned_inline(backend: Backend, *, read_only: bool) -> bool:
    """Whether the backend's declared input transport inlines inputs for one call's access mode."""
    transport = backend.input_transport
    return transport is InputTransport.INLINE or (transport is InputTransport.INLINE_WHEN_READ_ONLY and read_only)


def prepare_sanctioned_inputs(backend: Backend, cwd: Path, inputs: Mapping[str, Path], *,
                              read_only: bool) -> PreparedSanctionedInputs:
    """Capture a closed logical-label mapping for one backend call."""
    canonical_cwd = _canonical_cwd(cwd)
    inline = sanctioned_inline(backend, read_only=read_only)
    if not inline and len(inputs) > SANCTIONED_EXACT_INPUT_MAX_FILES:
        raise SanctionedInputUnavailable("sanctioned input file count limit exceeded")
    diff_reference = backend.input_transport is InputTransport.DIFF_REFERENCE
    prepared: list[CapturedInput] = []
    aggregate = 0
    for label, path in sorted(inputs.items()):
        if not label or len(label) > 128 or any(ord(c) < 32 or ord(c) == 127 or c in '<>"' for c in label):
            raise SanctionedInputUnavailable("sanctioned input label is invalid")
        if label == "diff" and diff_reference:
            prepared.append(capture_diff_reference(label, path))
            continue
        prepared.append(_capture(label, path, *_allowance(label, aggregate, inline=inline), keep_text=inline))
        aggregate += prepared[-1].size
    return PreparedSanctionedInputs(inline, tuple(prepared), backend, canonical_cwd, read_only)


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
    return encoded[:budget_bytes - len(marker_bytes)].decode("utf-8", errors="ignore") + marker
