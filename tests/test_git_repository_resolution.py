"""Local github.com identity: grammar, selection order and credential-free provenance."""

from typing import TYPE_CHECKING

from daydream.git.github import resolve_repository
from daydream.git.models import RepoId, RepoProvenance
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from pathlib import Path

_ACME = RepoId(owner="acme", name="widgets")


def test_repository_identity_grammar_admits_only_unambiguous_github_identities(git_repo: Path) -> None:
    """Invalid overrides never fall back to a valid origin; only exact github.com remotes resolve."""
    for override, expected in [
        ("acme/widgets", _ACME), ("github.com/acme/widgets", _ACME),
        ("https://github.com/acme/widgets.git", _ACME), ("acme/widgets.git", RepoId(owner="acme", name="widgets.git")),
    ]:
        assert resolve_repository(git_repo, environment={"GH_REPO": override}) == expected
    git(git_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    for identity in [
        " acme/widgets", "acme/widgets\x00", "acme/widgets/extra", "acme/..", "acme/widget%73",
        "https://github.com:443/acme/widgets", "https://github.com/acme/widgets?token=secret",
        "https://github.com/acme/widgets#fragment", "https://foreign.invalid/acme/widgets",
    ]:
        assert resolve_repository(git_repo, environment={"GH_REPO": identity}) is None, identity
    for origin in [
        "https://github.com/acme/widgets", "https://github.com/acme/widgets.git",
        "https://user:password@github.com/acme/widgets.git", "git@github.com:acme/widgets.git",
        "ssh://git@github.com/acme/widgets.git",
    ]:
        git(git_repo, "remote", "set-url", "origin", origin)
        assert resolve_repository(git_repo, environment={}) == _ACME, origin
    for origin in [
        "ssh://git@github.com:22/acme/widgets", "https://github.com/acme/widgets/extra",
        "https://github.com.evil.invalid/acme/widgets", "file:///acme/widgets",
        "https://github.com/acme/widgets\nhttps://github.com/acme/other",
    ]:
        git(git_repo, "remote", "set-url", "origin", origin)
        assert resolve_repository(git_repo, environment={}) is None, origin


def test_selection_follows_explicit_then_gh_repo_gh_resolved_upstream_origin(git_repo: Path) -> None:
    """Local Git configuration selects the base repository in that order; a non-github.com host resolves nothing."""
    git(git_repo, "remote", "add", "origin", "https://github.com/fork/widgets.git")
    assert resolve_repository(git_repo, environment={}) == RepoId(owner="fork", name="widgets")
    git(git_repo, "remote", "add", "upstream", "git@github.com:acme/widgets.git")
    assert resolve_repository(git_repo, environment={}) == _ACME
    git(git_repo, "remote", "add", "mirror", "https://github.com/mirror/widgets.git")
    git(git_repo, "config", "remote.mirror.gh-resolved", "base")
    assert resolve_repository(git_repo, environment={}) == RepoId(owner="mirror", name="widgets")
    git(git_repo, "config", "remote.mirror.gh-resolved", "pinned/widgets")
    assert resolve_repository(git_repo, environment={}) == RepoId(owner="pinned", name="widgets")
    captured = {"GH_REPO": "captured/repository"}
    assert resolve_repository(git_repo, environment=captured) == RepoId(owner="captured", name="repository")
    assert resolve_repository(git_repo, "explicit/repository", environment=captured) == RepoId(
        owner="explicit", name="repository")
    assert resolve_repository(git_repo, "invalid/extra/path", environment=captured) is None
    assert resolve_repository(git_repo, "explicit/repository", environment={"GH_HOST": "foreign.invalid"}) is None


def test_provenance_strips_credentials_and_keeps_identity() -> None:
    """Recorded provenance keeps github.com identity and never userinfo or credential queries (#981)."""
    for raw in ("git@github.com:o/r.git", "ssh://git@github.com/o/r.git",
                "https://user:ghp_secret@github.com/o/r.git?token=abc"):
        assert RepoProvenance.from_remote_url(raw) == RepoProvenance(
            url="https://github.com/o/r", repository=RepoId(owner="o", name="r")), raw
