"""Canonical paths shared by live, bundled, and hydrated evidence documents."""
from pathlib import Path

# Run-document layout: this module is the sole declaration of
# <root>/runs/<session_id>/evidence.otlp.jsonl and the sibling
# <root>/runs/<session_id>/forks/<descriptor>.otlp.jsonl set. The same shape is
# carried by the live <target>/.daydream root, the public live root, a
# --dump-artifacts bundle and the hydrated index root; every reader composes it
# through the helpers below rather than retyping the names. The bundle's other
# files (diff, deep/, findings) are deliberately not unified with this shape.
RUNS_DIRNAME = "runs"


DOCUMENT_SUFFIX = ".otlp.jsonl"


RUN_DOCUMENT_NAME = "evidence" + DOCUMENT_SUFFIX


SIBLINGS_DIRNAME = "forks"


PARTIAL_SUFFIX = ".partial"


_DAYDREAM_DIRNAME = ".daydream"


def run_directory(root: Path, session_id: str) -> Path:
    """Return the per-run directory under the layout *root*.

    *root* is any layout root (the live ``<target>/.daydream``, the public live
    root, a run bundle, or the hydrated index root); this helper composes no
    ``.daydream`` segment and validates no session identity -- callers own both.
    """
    return root / RUNS_DIRNAME / session_id


def run_document_path(run_dir: Path) -> Path:
    """Return the run's root evidence document within *run_dir*.

    Takes the run directory, not ``(root, session_id)``: three callers hold one
    and no root. It performs no existence or identity validation.
    """
    return run_dir / RUN_DOCUMENT_NAME


def siblings_directory(run_dir: Path) -> Path:
    """Return the directory holding a run's sibling evidence documents."""
    return run_dir / SIBLINGS_DIRNAME


def sibling_document_path(run_dir: Path, name: str) -> Path:
    """Return a named sibling document path within *run_dir*.

    *name* is the full file name (e.g. ``"deep-python.otlp.jsonl"``); the helper adds
    the siblings directory and nothing else. It validates no duplicate or
    descriptor identity.
    """
    return siblings_directory(run_dir) / name


def partial_document_path(document: Path) -> Path:
    """Return the partial-write variant of an explicit output *document*.

    The ``.partial`` suffix is appended after the existing suffix, so dotted names
    are preserved (``a.b.json`` -> ``a.b.json.partial``). The helper only composes
    the path; the caller owns deciding when a document is partial.
    """
    return document.with_suffix(document.suffix + PARTIAL_SUFFIX)


def default_trajectory_path(target_dir: Path, session_id: str) -> Path:
    """Return the default root evidence path under ``<target>/.daydream/runs/<session_id>/``.

    The session_id segment guarantees uniqueness per run; the recorder
    creates the directory before its first write.
    """
    return run_document_path(run_directory(target_dir / _DAYDREAM_DIRNAME, session_id))


def _run_document_paths(run_dir: Path) -> list[Path]:
    """The root evidence document plus its sorted sibling documents directly under *run_dir*."""
    paths = [path for path in (run_document_path(run_dir),) if path.is_file()]
    siblings = siblings_directory(run_dir)
    if siblings.is_dir():
        paths.extend(path for path in sorted(siblings.glob(f"*{DOCUMENT_SUFFIX}")) if path.is_file())
    return paths


def collect_trajectory_paths(run_dir: Path) -> list[Path]:
    """Collect evidence documents for *run_dir*, the root document first.

    Looks for the root document plus its sibling documents directly under
    *run_dir*; when neither exists, falls back to the most recently modified
    ``runs/<session_id>/`` run beneath it.
    """
    paths = _run_document_paths(run_dir)
    if not paths:
        candidates = list(run_dir.glob(f"{RUNS_DIRNAME}/*/{RUN_DOCUMENT_NAME}"))
        if candidates:
            paths = _run_document_paths(max(candidates, key=lambda path: path.stat().st_mtime).parent)
    return paths
