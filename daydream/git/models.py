"""Git and GitHub value types: errors, exact path states, captured files, auth and identity.

Every type here is data. Subprocess and HTTP behavior lives in ``repo``, ``snapshot``,
``worktree_state`` and ``github``; this module only parses and validates values.
"""

from __future__ import annotations

import math
import os
import re
import stat
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, PrivateAttr

from daydream.repo_config import StrictModel
from daydream.repository_paths import git_observed_path_is_confined

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

FULL_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


class GitError(Exception):
    """A Git or GitHub operation failed; the message never carries credentials."""


class GitTimeoutError(GitError):
    """A subprocess or request timed out after its bounded retries."""


class PathAbsentError(GitError):
    """Git or GitHub proved the path absent; transport and storage failures are never absence."""


class FrozenSourceRejected(GitError):
    """A selected path is not a bounded regular blob; another selection can resolve it."""


class SnapshotPreparationError(GitError):
    """An isolated repository could not be prepared."""


class SourceTooLargeError(GitError):
    """Source trees or diff exceed Daydream's supported size bounds."""


class BranchNotFoundError(GitError):
    """A referenced branch does not exist locally or on origin."""


class WrongBranchError(GitError):
    """A fixing run on the base branch would review the base branch against itself."""


class DeadlineExpired(GitError):
    """A GitHub request was refused before sending because its shared deadline expired."""


class GitHubHTTPError(GitError):
    """GitHub answered with a non-success HTTP status."""

    def __init__(self, message: str, *, status: int) -> None:
        super().__init__(message)
        self.status = status


class RateLimitError(GitHubHTTPError):
    """GitHub rate-limited the request; ``retry_after`` comes from its response headers."""

    def __init__(self, message: str, *, status: int, retry_after: float | None) -> None:
        super().__init__(message, status=status)
        self.retry_after = retry_after


# --- Exact path states -------------------------------------------------------------------


class MissingPath(StrictModel):
    """The path does not exist."""
    state: Literal["missing"] = "missing"
    path: str
    mode: None = None
    digest: None = None


class RegularPath(StrictModel):
    """A regular file: its exact permission bits and Git blob id."""
    state: Literal["regular"] = "regular"
    path: str
    mode: int
    digest: str


class SymlinkPath(StrictModel):
    """A symbolic link whose target is stored as a Git blob."""
    state: Literal["symlink"] = "symlink"
    path: str
    mode: Literal[0o120000] = 0o120000
    digest: str


class GitlinkPath(StrictModel):
    """A submodule pinned at a commit."""
    state: Literal["gitlink"] = "gitlink"
    path: str
    mode: Literal[0o160000] = 0o160000
    digest: str


type GitPathState = Annotated[MissingPath | RegularPath | SymlinkPath | GitlinkPath, Field(discriminator="state")]


def path_state(path: str, mode: int, oid: str) -> GitPathState:
    """Classify one Git tree or index entry by its mode."""
    if mode == 0o120000:
        return SymlinkPath(path=path, digest=oid)
    if mode == 0o160000:
        return GitlinkPath(path=path, digest=oid)
    return RegularPath(path=path, mode=mode, digest=oid)


# --- Captured source files ---------------------------------------------------------------


class TextSource(StrictModel):
    """A regular blob whose bytes decode as UTF-8."""
    kind: Literal["text"] = "text"
    oid: str
    content: bytes
    mode: str | None = None


class BinarySource(StrictModel):
    """A regular blob that is not UTF-8 text."""
    kind: Literal["binary"] = "binary"
    oid: str
    content: bytes


class TooLargeSource(StrictModel):
    """A regular blob over the bounded retrieval limit; its bytes are never read."""
    kind: Literal["too-large"] = "too-large"
    oid: str
    size: int


class MissingSource(StrictModel):
    """No regular blob exists at the selector: absent, or a directory, symlink or submodule."""
    kind: Literal["missing"] = "missing"
    absent: bool


type CapturedFile = Annotated[
    TextSource | BinarySource | TooLargeSource | MissingSource, Field(discriminator="kind")
]


def blob_bytes(file: CapturedFile) -> tuple[str, bytes]:
    """A regular blob's ``(oid, bytes)``; absence raises ``PathAbsentError``, anything else is rejected."""
    if isinstance(file, TextSource | BinarySource):
        return file.oid, file.content
    if isinstance(file, MissingSource) and file.absent:
        raise PathAbsentError("frozen source path is absent at the revision")
    raise FrozenSourceRejected("captured revision file exceeds the bounded retrieval limit"
                               if isinstance(file, TooLargeSource) else "frozen source is not a regular blob")


# --- Repository identity -----------------------------------------------------------------

_OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,100}")
# The SCP form (host:path with no scheme), which urllib cannot interpret.
_SCP_RE = re.compile(r"^(?:[^@/]+@)?([^:/]+):(/?.+)$")


def _url_path(url: str, ssh: bool) -> str | None:  # noqa: FBT001 - mirrors from_github_url's flag
    """The path of a github.com HTTPS (or, with ``ssh``, ``ssh://git@``) URL."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    # A remote's HTTPS userinfo is a credential, not identity; ssh must log in as ``git``.
    user_ok = (parts.username == "git" and parts.password is None if parts.scheme == "ssh"
               else ssh or parts.username is None)
    if (parts.scheme not in ({"https", "ssh"} if ssh else {"https"}) or parts.hostname != "github.com"
            or port is not None or parts.query or parts.fragment
            or not user_ok or not parts.path.startswith("/")):
        return None
    return parts.path[1:]


class RepoId(StrictModel):
    """One GitHub ``owner/name`` identity; every slug and URL is parsed here."""
    owner: str
    name: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"

    @classmethod
    def parse(cls, slug: str) -> RepoId | None:
        """Admit exactly GitHub's owner/name grammar, never ``.``/``..`` or extra segments."""
        owner, sep, name = slug.partition("/")
        if not sep or not _OWNER_RE.fullmatch(owner) or not _NAME_RE.fullmatch(name) or name in {".", ".."}:
            return None
        return cls(owner=owner, name=name)

    @classmethod
    def require(cls, slug: str) -> RepoId:
        repo = cls.parse(slug)
        if repo is None:
            raise GitError(f"invalid GitHub repository slug {slug[:120]!r}")
        return repo

    @classmethod
    def from_github_url(cls, url: str, *, ssh: bool) -> RepoId | None:
        """Parse an unambiguous github.com HTTPS (or, with ``ssh``, git@/ssh) URL without credentials."""
        if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
            return None
        path = url.removeprefix("git@github.com:") if ssh and url.startswith("git@github.com:") else _url_path(url, ssh)
        return None if path is None else cls.parse(path.removesuffix(".git"))


class RepoProvenance(StrictModel):
    """Credential-free provenance for any remote; ``repository`` is set only for github.com."""
    url: str
    repository: RepoId | None

    @classmethod
    def from_remote_url(cls, raw: str) -> RepoProvenance | None:
        """Leniently normalize a remote to ``https://host/owner/name`` without userinfo or query."""
        parts = urlsplit(raw.strip()) if raw.strip() else None
        if parts is not None and parts.scheme and parts.netloc:
            host, path = parts.hostname or "", parts.path
        elif parts is not None and (scp := _SCP_RE.match(raw)):
            host, path = scp.groups()
        else:
            return None
        segments = [part for part in path.strip("/").removesuffix(".git").split("/") if part]
        if len(segments) < 2:
            return None
        owner, name = segments[-2:]
        github = host.lower() == "github.com"
        return cls(url=f"https://{host.lower()}/{owner}/{name}",
                   repository=RepoId.parse(f"{owner}/{name}") if github else None)


# --- GitHub authentication ---------------------------------------------------------------


class EnvTokenAuth(StrictModel):
    """A token supplied by the session environment (``GH_TOKEN``/``GITHUB_TOKEN``)."""
    kind: Literal["env"] = "env"
    token: str = Field(repr=False)


class GhCliTokenAuth(StrictModel):
    """The interactive ``gh auth token`` credential, resolved once on first request."""
    kind: Literal["gh-cli"] = "gh-cli"
    _token: str | None = PrivateAttr(default=None)

    def token(self, fetch: Callable[[], str]) -> str:
        if self._token is None:
            self._token = fetch()
        return self._token


class AppInstallationAuth(StrictModel):
    """A repository-scoped App installation token, refreshed before expiry under a lock."""
    kind: Literal["app"] = "app"
    app_id: int
    private_key: str = Field(repr=False)
    installation_id: int
    repository: RepoId
    identity: str
    _token: str = PrivateAttr(default="")
    _expires_at: float = PrivateAttr(default=0.0)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def token(self, exchange: Callable[[], tuple[str, float]], *, now: float, skew: float) -> str:
        """The cached token, re-exchanged under the lock once it is within ``skew`` of expiry."""
        with self._lock:
            if now >= self._expires_at - skew:
                self._token, self._expires_at = exchange()
            return self._token


type GitHubAuth = Annotated[EnvTokenAuth | GhCliTokenAuth | AppInstallationAuth, Field(discriminator="kind")]


@dataclass(frozen=True)
class GitHubRequestBudget:
    """Shared absolute deadline and per-request cap for bounded GitHub reads."""
    deadline: float
    per_request_seconds: float
    monotonic: Callable[[], float] = field(repr=False)

    def next_timeout(self) -> float:
        """Return min(cap, remaining), raising once the deadline has passed."""
        timeout = min(self.per_request_seconds, self.deadline - self.monotonic())
        if not math.isfinite(timeout) or timeout <= 0:
            raise DeadlineExpired("GitHub request deadline expired")
        return timeout


@dataclass(frozen=True)
class GitHubPageLimits:
    """Manual pagination limits for bounded collection reads."""
    per_page: int = 100
    max_pages: int = 10


def source_git_dir(source: Path) -> tuple[Path, Path]:
    """Resolve a checkout's ``(git_dir, common_dir)`` from files alone, never running Git in it."""
    marker = source / ".git"
    if marker.is_symlink():
        raise GitError("source Git directory cannot be a symlink")
    git_dir = marker if marker.is_dir() else (source / marker.read_text().removeprefix("gitdir: ").strip()).resolve()
    common_file = git_dir / "commondir"
    common = (git_dir / common_file.read_text().strip()).resolve() if common_file.exists() else git_dir
    if not (common / "objects").is_dir() or (common / "objects").is_symlink():
        raise GitError("source object directory is unavailable")
    return git_dir, common


def _small(path: Path, limit: int = 4096) -> str:
    """A bounded regular file's text, never following a symlink."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or len(body := stream.read(limit + 1)) > limit:
                raise GitError("source Git evidence must be a bounded regular file")
    except OSError as exc:
        raise GitError("source Git evidence is unavailable") from exc
    return body.decode("utf-8", "surrogateescape")


def source_head(git_dir: Path, common: Path) -> str:
    """Resolve HEAD from files alone (loose or packed ref), never running Git or reading its config."""
    value = _small(git_dir / "HEAD").rstrip(" \t\r\n\v\f")  # Git trims ASCII whitespace only.
    if not value.startswith("ref: "):
        return value
    ref = value.removeprefix("ref: ")
    if not ref.startswith("refs/") or re.search(r"[\x00-\x20\x7f\\]", ref) or not git_observed_path_is_confined(
            common, ref):
        raise GitError("source HEAD reference is malformed")
    if (common / ref).exists():
        return _small(common / ref).strip()
    packed = _small(common / "packed-refs", 8 << 20).split("\n") if (common / "packed-refs").exists() else []
    if len(matches := [oid for oid, _, name in (line.partition(" ") for line in packed) if name == ref]) != 1:
        raise GitError("source HEAD reference is unavailable")
    return matches[0]
