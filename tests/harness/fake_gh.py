"""In-process fake GitHub: canned REST/GraphQL replies over ``httpx.MockTransport``.

Production reaches GitHub only through ``daydream.git.github`` (``TRANSPORT``) plus two ``gh``
subprocesses (``gh auth token``, ``gh secret set``). The fake answers canned ``METHOD endpoint``
responses (query-string keys first, then the bare path), records every request, and fails
anything it does not own instead of inventing success. GraphQL review-thread queries validate
against the checked-in schema subset. The suite-wide guard fails a test that reaches GitHub
without a fake.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import httpx

from daydream.review_publish.models import finding_marker
from tests.harness import github_schema

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    import pytest

FAKE_TOKEN = "ghs_fake_gh_token_0000000000"
_EMPTY_THREADS: dict[str, Any] = {"data": {"repository": {"pullRequest": {"reviewThreads": {
    "pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": []}}}}}
_EMPTY_LISTS = re.compile(r"repos/[^/]+/[^/]+/(?:pulls/\d+/(?:reviews|files|comments)|issues/\d+/comments)")
_PULL = re.compile(r"repos/([^/]+/[^/]+)/pulls(?:/(\d+))?")
_SCOPE = re.compile(r"(?:repos/([^/]+/[^/]+)|orgs/([^/]+))/actions/(secrets|variables)(?:/[^/]+)?")


_SYNC = "fake_gh_sync"


class _Transport(httpx.MockTransport):
    """Marks synchronous requests so ``serve_blocking`` holds only awaitable ones."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.extensions[_SYNC] = True
        return super().handle_request(request)


def _reply(value: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=value)


def _error(message: str) -> httpx.Response:
    """A canned failure: the ``HTTP nnn`` token in the message selects the status (default 500)."""
    match = re.search(r"\bHTTP (\d{3})\b", message)
    return _reply({"message": message}, int(match.group(1)) if match else 500)


def thread(comment_id: str, body: str, *, author: str | None = None,
           viewer_did_author: bool | None = None) -> dict[str, Any]:
    """One unresolved reviewThreads node carrying a single comment; absent attribution stays absent."""
    comment: dict[str, Any] = {"id": comment_id, "body": body, "isMinimized": False}
    if author is not None:
        comment["author"] = {"login": author}
    if viewer_did_author is not None:
        comment["viewerDidAuthor"] = viewer_did_author
    return {"isResolved": False, "comments": {"nodes": [comment], "pageInfo": {"hasNextPage": False,
                                                                              "endCursor": None}}}


@dataclass
class GhCall:
    """One recorded API request: slash-free endpoint, JSON payload, query and bearer token."""

    endpoint: str
    payload: Any
    query: str = ""
    token: str | None = None


@dataclass
class GhSetCall:
    """Secret/variable write recorded for credential-transport assertions."""

    name: str | None
    org: str | None
    repo: str | None
    argv: list[str]
    stdin: str


@dataclass
class FakeGh:
    """Driver/inspector for the in-process fake GitHub."""

    monkeypatch: pytest.MonkeyPatch
    responses: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    # A ``serve_blocking`` request sets ``blocked`` once in flight and ``released`` when cancelled.
    blocked: threading.Event = field(default_factory=threading.Event)
    released: threading.Event = field(default_factory=threading.Event)
    holding: set[str] = field(default_factory=set)
    thread_pages: dict[str | None, Any] = field(default_factory=dict)
    _seq: int = 0

    # --- inspection ---------------------------------------------------------

    def calls(self, method: str, endpoint: str | None = None) -> list[GhCall]:
        """Recorded API requests matching ``method`` (and ``endpoint`` without its query, if given)."""
        wanted = endpoint.lstrip("/").split("?")[0] if endpoint is not None else None
        return [GhCall(r["endpoint"], r["payload"], r["query"], r["token"]) for r in self.records
                if r.get("method") == method.upper() and wanted in (None, r["endpoint"])]

    def requests(self) -> list[dict[str, Any]]:
        """Every request (API or ``gh`` process) in order."""
        return list(self.records)

    def secret_set_calls(self) -> list[GhSetCall]:
        out = []
        for record in self.records:
            argv = record.get("argv") or []
            if argv[1:3] == ["secret", "set"]:
                flag = argv[4] if len(argv) > 5 else ""
                out.append(GhSetCall(argv[3], argv[5] if flag == "--org" else None,
                                     argv[5] if flag == "--repo" else None, argv, record["stdin"]))
        return out

    def variable_set_calls(self) -> list[GhSetCall]:
        out = []
        for record in self.records:
            match = _SCOPE.fullmatch(record.get("endpoint", ""))
            if record.get("method") in ("POST", "PATCH") and match and match.group(3) == "variables":
                payload = record["payload"]
                out.append(GhSetCall(payload["name"], match.group(2), match.group(1), [], payload["value"]))
        return out

    # --- canned-response configuration ---------------------------------------

    def set_response(self, method: str, endpoint: str | None = None, value: Any = None) -> None:
        """Configure a ``METHOD endpoint`` reply, or the named ``diff-paths`` key.

        ``None`` answers HTTP 404; ``{"__error__": msg}`` fails with the ``HTTP nnn`` in ``msg``; a callable
        computes each reply from the request payload.
        """
        if endpoint is None:
            self.responses[method] = value
        else:
            self.responses[f"{method.upper()} {endpoint.lstrip('/')}"] = value

    def transport(self) -> httpx.MockTransport:
        """A transport answering from this fake (``serve_blocking`` replies are awaitables)."""
        return _Transport(cast("Callable[[httpx.Request], httpx.Response]", self.handle))

    def serve_blocking(self, method: str, endpoint: str) -> None:
        """Hold asynchronous requests open until their caller cancels; synchronous reads keep their reply."""
        self.holding.add(f"{method.upper()} {endpoint.lstrip('/')}")

    async def _block(self) -> httpx.Response:
        self.blocked.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.released.set()
        raise AssertionError("unreachable")

    def serve_pull(self, repo: str, number: int, *, head: tuple[str, str], base: tuple[str, str] = ("main", "0" * 40),
                   head_repo: str | None = None) -> dict[str, Any]:
        """Serve one open REST pull request (``head``/``base`` are ``(ref, sha)``) by number and as the open list."""
        owner = {"login": head_repo.partition("/")[0]} if head_repo is not None else None
        pull = {
            "number": number, "title": "Fix", "body": "", "state": "open",
            "html_url": f"https://github.com/{repo}/pull/{number}",
            "head": {"ref": head[0], "sha": head[1], "user": owner, "repo": None if head_repo is None else {
                "name": head_repo.partition("/")[2], "full_name": head_repo, "owner": owner}},
            "base": {"ref": base[0], "sha": base[1]},
        }
        self.set_response("GET", f"repos/{repo}/pulls/{number}", pull)
        self.set_response("GET", f"repos/{repo}/pulls", [pull])
        return pull

    def serve_open_pr(self, target: Path, *, number: int = 7) -> None:
        """Select acme/widgets and serve its open PR at the fixture's real head and base tip."""
        from tests.harness.git_helpers import git

        self.monkeypatch.setenv("GH_REPO", "acme/widgets")
        self.serve_pull("acme/widgets", number, head=("feature", git(target, "rev-parse", "HEAD")),
                        base=("main", git(target, "rev-parse", "main")), head_repo="acme/widgets")

    def serve_secret_list(self, names: list[str]) -> None:
        self.responses["secret-list"] = names

    def serve_variable_list(self, names: list[str]) -> None:
        self.responses["variable-list"] = names

    def serve_installations(self, installations: list[dict[str, Any]]) -> None:
        """Serve App installations with ``account.login`` for owner verification."""
        self.set_response("GET", "app/installations", installations)

    def serve_prior_issue_comments(self, comments: list[dict[str, Any]], *, repo: str = "acme/widgets",
                                   number: int = 7) -> None:
        """Serve REST issue comments for a PR (diagram inventory needs node_id, a marked body, user.login)."""
        self.set_response("GET", f"repos/{repo}/issues/{number}/comments", comments)

    def serve_thread_pages(self, *pages: list[dict[str, Any]]) -> None:
        """Serve reviewThreads node pages; page ``i`` follows cursor ``CURSOR_i`` and links the next."""
        self.thread_pages = {None if i == 0 else f"CURSOR_{i}": {"data": {"repository": {"pullRequest": {
            "reviewThreads": {"pageInfo": {"hasNextPage": i + 1 < len(pages),
                                           "endCursor": f"CURSOR_{i + 1}" if i + 1 < len(pages) else None},
                              "nodes": nodes}}}}} for i, nodes in enumerate(pages)}

    def serve_prior_threads(self, *, fingerprints: list[str], authors: list[str] | None = None,
                            viewer_did_author: bool | None = None) -> None:
        """One unresolved inline thread per fingerprint; unspecified attribution fields stay absent."""
        if authors is not None and len(authors) != len(fingerprints):
            raise ValueError("authors must parallel fingerprints")
        self.serve_thread_pages([thread(f"RC_{i}", finding_marker(fingerprint),
                                        author=None if authors is None else authors[i - 1],
                                        viewer_did_author=viewer_did_author)
                                 for i, fingerprint in enumerate(fingerprints, start=1)])

    # --- transport ------------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response | Coroutine[Any, Any, httpx.Response]:
        endpoint = request.url.raw_path.decode().split("?")[0].lstrip("/").removeprefix("api/v3/")
        payload = json.loads(request.content) if request.content else None
        query = request.url.query.decode()
        token = request.headers.get("authorization", "").removeprefix("Bearer ") or None
        self.records.append({"method": request.method, "endpoint": endpoint, "payload": payload,
                             "query": query, "token": token, "accept": request.headers.get("accept")})
        if endpoint == "graphql" and "POST graphql" not in self.responses:
            return self._graphql(payload or {})
        if f"{request.method} {endpoint}" in self.holding and not request.extensions.get(_SYNC):
            return self._block()
        for key in (f"{request.method} {endpoint}?{query}", f"{request.method} {endpoint}"):
            if key in self.responses:
                value = self.responses[key]
                if value is None:
                    return _reply({"message": "Not Found"}, 404)
                if isinstance(value, dict) and isinstance(value.get("__error__"), str):
                    return _error(value["__error__"])
                return _reply(value(payload) if callable(value) else value)
        return self._builtin(request.method, endpoint, payload)

    def _builtin(self, method: str, endpoint: str, payload: Any) -> httpx.Response:
        if method == "GET" and _EMPTY_LISTS.fullmatch(endpoint):
            return _reply([])
        if method == "GET" and (pull := _PULL.fullmatch(endpoint)) is not None:
            # No served PR: the open list is empty and a numbered read proves absence.
            return _reply([]) if pull.group(2) is None else _reply({"message": "Not Found"}, 404)
        if method == "GET" and (scope := _SCOPE.fullmatch(endpoint)) is not None:
            names = self.responses.get(f"{scope.group(3)[:-1]}-list", [])
            return _reply({"total_count": len(names), scope.group(3): [{"name": n} for n in names]})
        if method in ("POST", "PATCH") and (scope := _SCOPE.fullmatch(endpoint)) is not None:
            return httpx.Response(201)
        if method == "POST" and re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+/reviews", endpoint):
            return _reply({"id": 1, "html_url": "https://github.test/fake/pull/7#pullrequestreview-1"})
        if method == "POST" and re.fullmatch(r"repos/[^/]+/[^/]+/issues/\d+/comments", endpoint):
            self._seq += 1
            return _reply({"id": 7000 + self._seq, "node_id": f"IC_fake{self._seq}",
                           "html_url": f"https://github.test/fake/pull/7#issuecomment-{7000 + self._seq}"})
        if method == "POST" and re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+/comments", endpoint):
            # GitHub 422s a file comment whose path is not in the PR diff; ``diff-paths`` reproduces it.
            allowed = self.responses.get("diff-paths")
            if allowed is not None and (payload or {}).get("path") not in allowed:
                return _error(f"HTTP 422: path {(payload or {}).get('path')!r} not in PR diff")
            self._seq += 1
            return _reply({"id": 9000 + self._seq, "html_url": "https://github.test/fake/pull/7#discussion_r1"})
        return _error(f"fake gh: no canned response for {method} {endpoint}")

    def _graphql(self, payload: dict[str, Any]) -> httpx.Response:
        query = payload.get("query", "")
        if "minimizeComment" in query:
            return _reply({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}})
        if "reviewThreads" in query:
            if unknown := github_schema.unknown_query_fields(query):
                return _error(f"fake gh: graphql query requests fields not in GitHub schema: {sorted(unknown)}")
            cursor = (payload.get("variables") or {}).get("cursor")
            return _reply(self.thread_pages[cursor] if self.thread_pages else _EMPTY_THREADS)
        return _error("fake gh: unrecognized graphql query")

    def run_gh(self, argv: list[str], value: str) -> subprocess.CompletedProcess[str]:
        """Answer the ``gh`` subprocesses production still runs."""
        self.records.append({"argv": list(argv), "stdin": value})
        if argv[1:3] == ["secret", "set"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[1:3] == ["auth", "token"]:
            return subprocess.CompletedProcess(argv, 0, FAKE_TOKEN + "\n", "")
        return subprocess.CompletedProcess(argv, 1, "", f"fake gh: unsupported invocation: {argv!r}\n")


@dataclass
class GhGuard:
    """Fail-closed stand-in for GitHub and ``gh`` when no fake owns them.

    Production sees a failure (so its error handling stays exercised); ``finish`` then fails
    the owning test, because production may swallow that failure.
    """

    log: Path
    requests: list[str] = field(default_factory=list)

    def calls(self) -> list[str]:
        logged = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        return [*logged, *self.requests]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(f"{request.method} {request.url.path}")
        return _error("gh guard: no fake owns this GitHub request")

    def finish(self) -> None:
        if calls := self.calls():
            raise AssertionError("test reached GitHub with no fake; request fake_gh:\n" + "\n".join(calls))


def install_gh_guard(root: Path, monkeypatch: pytest.MonkeyPatch) -> GhGuard:
    """Route GitHub requests and any ``gh`` on PATH to a guard that records and fails them."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    guard = GhGuard(root / "calls.log")
    shim = bin_dir / "gh"
    shim.write_text(f'#!/bin/sh\nprintf "%s\\n" "gh $*" >> "{guard.log}"\necho "gh guard: no fake owns" >&2\nexit 1\n',
                    encoding="utf-8")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(bin_dir), os.environ["PATH"])))
    monkeypatch.setattr("daydream.git.github.TRANSPORT", httpx.MockTransport(guard.handle))
    return guard


def install_fake_gh(monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    """Own GitHub for one test: the transport, an ambient token, and ``gh`` subprocesses."""
    fake = FakeGh(monkeypatch)
    monkeypatch.setenv("GH_TOKEN", FAKE_TOKEN)
    monkeypatch.setattr("daydream.git.github.TRANSPORT", fake.transport())
    real_run = subprocess.run

    def router(args: Any, *pargs: Any, **kwargs: Any) -> Any:
        if isinstance(args, list) and args and args[0] == "gh":
            return fake.run_gh(args, kwargs.get("input") or "")
        return real_run(args, *pargs, **kwargs)

    monkeypatch.setattr("daydream.git.github.subprocess.run", router)
    return fake
