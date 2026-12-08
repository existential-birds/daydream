"""Hosted-caller stand-ins for immutable inputs: the frozen review diff and a materialized bundle tree."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.git.repo import GitRepo, decode_diff
from daydream.git.snapshot import inert_env
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from daydream.immutable_review import ImmutableReviewInput

_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _storage(directory: str, **env: str) -> dict[str, str]:
    """Fresh default-configured storage under an inert environment."""
    git(Path(directory), "init", "--quiet", "--bare")
    return {**inert_env(Path(directory)), "GIT_DIR": directory, **env}


def immutable_review_diff(repo: Path, base: str, head: str) -> str:
    """The review diff ``prepare_immutable_source`` freezes for two commits, read from *repo*'s objects only."""
    with tempfile.TemporaryDirectory() as directory:
        env = _storage(directory, GIT_OBJECT_DIRECTORY=str(repo / ".git" / "objects"))
        proc = GitRepo(repo, env).run(f"--attr-source={head}", "diff", "--no-ext-diff", "--no-textconv", "--no-color",
                                      "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", check="diff failed")
    return decode_diff(proc.stdout)


def materialize_immutable_source(identity: ImmutableReviewInput, bundle: Path, destination: Path) -> None:
    """Write a bundle's head tree (raw blobs, modes and symlinks) plus an empty ``.git``, as hosted callers do."""
    head = identity.to_dict()["materialization"]["head_sha"]
    destination.mkdir()
    with tempfile.TemporaryDirectory() as directory:
        env = _storage(directory, GIT_WORK_TREE=str(destination), GIT_INDEX_FILE=f"{directory}/index")
        tree = GitRepo(destination, env)
        tree.run("bundle", "unbundle", str(bundle), check="bundle unbundle failed")
        tree.run("read-tree", head, check="read-tree failed")
        tree.run(f"--attr-source={_EMPTY_TREE}", "checkout-index", "--all", check="checkout failed")
    (destination / ".git").mkdir()
