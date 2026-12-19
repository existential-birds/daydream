import hashlib
import os
import stat
import subprocess
from typing import TYPE_CHECKING, Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from daydream.workspace import WorkContext

if TYPE_CHECKING:
    from pathlib import Path
type Files = dict[str, str] | dict[str, str | bytes]
def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    env = {**os.environ, **env} if env else None
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env, check=True).stdout.strip()
def commit(repo: Path, message: str) -> str:
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")
def work_context(repo: Path, *, run_id: str) -> WorkContext:
    head = git(repo, "rev-parse", "HEAD")
    return WorkContext(repo=repo, source=repo, base_branch="main", base_sha=head, head_branch="main", head_sha=head,
                       run_id=run_id)
def init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Tester")
def repo_with_main(parent: Path, name: str = "repo") -> Path:
    repo = parent / name
    init_repo(repo)
    write_and_stage(repo, "base.txt", "base\n")
    commit(repo, "initial")
    return repo
def write_and_stage(repo: Path, files: Files | str, content: str | bytes = "") -> None:
    files = {files: content} if isinstance(files, str) else files
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)
    if files:
        git(repo, "add", "--", *files)
def seed_feature_branch(repo: Path, *, base: Files, feature: Files) -> str:
    init_repo(repo)
    write_and_stage(repo, base)
    commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    write_and_stage(repo, feature)
    return commit(repo, "feature")
def bare_remote(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--bare", "-b", "main")
    return path
type TreeEntry = tuple[str, int, str | None]
def tree_entries(root: Path, *paths: Path) -> tuple[TreeEntry, ...]:
    entries: list[TreeEntry] = []
    pending = sorted((path for path in paths if os.path.lexists(path)), reverse=True)
    while pending:
        path = pending.pop()
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            pending.extend(sorted(path.iterdir(), key=lambda child: os.fsencode(child.name), reverse=True))
        content = None if stat.S_ISDIR(mode) else str(path.readlink()) if stat.S_ISLNK(mode) else (
            hashlib.sha256(path.read_bytes()).hexdigest())
        entries.append((path.relative_to(root).as_posix(), mode, content))
    return tuple(entries)
def public_tree(root: Path) -> tuple[TreeEntry, ...]:
    return tree_entries(root, root / ".daydream", root / ".review-output.md")
def workflow_triggers(wf: dict[str, Any]) -> dict[str, Any]:
    on = next((value for key, value in wf.items() if key in ("on", True)), None)
    return on if isinstance(on, dict) else {}

def generate_rsa_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()
