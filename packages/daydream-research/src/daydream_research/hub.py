"""Optional Hugging Face boundary for private, commit-pinned JSONL datasets."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_REVISION = re.compile(r"[0-9a-f]{40}")


class HubError(ValueError):
    """A value-free diagnostic safe to persist in the local upload queue."""

    def __init__(self, code: str) -> None:
        self.code = code if re.fullmatch(r"[a-z][a-z0-9_]*", code) else "network_failed"
        super().__init__(self.code)


class HubConflict(Exception):
    """The branch changed before a guarded commit could be installed."""


def pinned_revision(value: object) -> str:
    """Return ``value`` when it is an exact lowercase 40-character commit SHA."""
    if not isinstance(value, str) or _REVISION.fullmatch(value) is None:
        raise HubError("invalid_revision")
    return value


def _load_hf() -> tuple[Any, Any]:
    try:
        import huggingface_hub  # noqa: PLC0415 - optional, only explicit Hub work imports it
        from huggingface_hub import errors  # noqa: PLC0415
    except ImportError:
        raise HubError("missing_hub_dependency") from None
    return huggingface_hub, errors


@contextmanager
def _sdk_boundary() -> Iterator[None]:
    """Map any SDK failure to ``network_failed`` so no payload, credential or path escapes."""
    try:
        yield
    except HubError, HubConflict:
        raise
    except Exception:  # noqa: BLE001 - the SDK raises arbitrary types; fail closed and value-free
        raise HubError("network_failed") from None


class HfDatasetHub:
    """One guarded HF tree commit; credentials remain inside the SDK boundary."""

    def __init__(self) -> None:
        self._hf, self._errors = _load_hf()
        with _sdk_boundary():
            self._api = self._hf.HfApi(token=os.environ.get("HF_TOKEN"))

    def private_revision(self, repo_id: str) -> str:
        with _sdk_boundary():
            info = self._api.repo_info(repo_id=repo_id, repo_type="dataset", revision="main")
        if getattr(info, "private", None) is not True:
            raise HubError("public_destination")
        return pinned_revision(getattr(info, "sha", None))

    def read_file(self, repo_id: str, path: str, revision: str) -> bytes | None:
        revision = pinned_revision(revision)
        with _sdk_boundary():
            try:
                local = self._api.hf_hub_download(
                    repo_id=repo_id, filename=path, repo_type="dataset", revision=revision,
                )
            except self._errors.RemoteEntryNotFoundError:
                return None
            # HF's normal snapshot cache uses symlinks to immutable blob files.
            source = Path(local).resolve(strict=True)
            if not source.is_file():
                raise HubError("network_failed")
            return source.read_bytes()

    def commit(self, repo_id: str, files: Mapping[str, bytes], parent_revision: str) -> str:
        parent_revision = pinned_revision(parent_revision)
        with _sdk_boundary():
            operations = [self._hf.CommitOperationAdd(path_in_repo=path, path_or_fileobj=data)
                          for path, data in sorted(files.items())]
            try:
                result = self._api.create_commit(
                    repo_id=repo_id, repo_type="dataset", operations=operations,
                    commit_message="daydream JSONL snapshot", revision="main", parent_commit=parent_revision,
                    create_pr=False, run_as_future=False,
                )
            except self._errors.HfHubHTTPError as error:
                if getattr(getattr(error, "response", None), "status_code", None) == 412:
                    raise HubConflict("concurrent_update") from None
                raise
        return pinned_revision(getattr(result, "oid", None))
