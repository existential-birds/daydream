"""Describe the Daydream executable that produced a record, separately from the reviewed repository.

Each fallible field reports ``unknown`` rather than fabricating a value or
aborting capture. Container identity is opt-in through DAYDREAM_IMAGE_DIGEST.
"""

import json
import os
from importlib.metadata import distribution
from pathlib import Path

import daydream
from daydream import git_ops
from daydream.git_ops import GitError


def _install_source() -> str:
    """Return editable, git, package, or unknown from the installed distribution; never raise."""
    try:
        direct_url = distribution("daydream").read_text("direct_url.json")
        if direct_url is None:
            return "package"  # No install-time VCS/editable marker.
        info = json.loads(direct_url)
        dir_info = info.get("dir_info")
        if isinstance(dir_info, dict) and dir_info.get("editable"):
            return "editable"
        return "git" if info.get("vcs_info") else "unknown"
    except Exception:  # noqa: BLE001 - an unknown install source never fails capture
        return "unknown"


def capture_producer_provenance() -> dict[str, str | bool]:
    """Capture version, install source, commit, dirty state, and image digest independently."""
    package_dir = Path(daydream.__file__).parent
    try:
        commit = git_ops.head_sha(package_dir)
    except GitError:
        commit = "unknown"
    dirty: bool | str
    try:
        dirty = bool(git_ops.status_porcelain(package_dir))
    except GitError:
        dirty = "unknown"
    return {
        "version": daydream.__version__,
        "install_source": _install_source(),
        "commit": commit,
        "dirty": dirty,
        "container_digest": os.environ.get("DAYDREAM_IMAGE_DIGEST") or "unknown",
    }
