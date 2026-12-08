"""The ``daydream.hub.v3`` manifest format and the optional Hugging Face boundary for private,
commit-pinned JSONL datasets."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel
from daydream.run_record.model import RUN_SCHEMA_VERSION, Identity, Sha256, StoreError
from daydream.run_record.store import record_name
from daydream.run_record.stream import parse_run
from daydream_research.observation import parse_observation

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from daydream_research.run_shards import Record

_REVISION = re.compile(r"[0-9a-f]{40}")
MANIFEST_PATH = "manifest.json"
RECORD_SCHEMAS = {"runs": [RUN_SCHEMA_VERSION], "observations": ["daydream.observation.v4"]}
_IDENTITY_FIELDS = {"runs": "run_id", "observations": "observation_id"}
_PARSERS = {"runs": parse_run, "observations": parse_observation}
_VERSION = "daydream.hub.v3"
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
MAX_HUB_BYTES = 64 * 1024 * 1024


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_line(value: object) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def empty_manifest() -> Record:
    return {"schema_version": _VERSION, "record_schemas": dict(RECORD_SCHEMAS),
            "shards": {kind: [] for kind in RECORD_SCHEMAS}}


def validate_repo(repo_id: str) -> None:
    if not _REPO.fullmatch(repo_id) or ".." in repo_id:
        raise StoreError("invalid_repository")


class ManifestRecord(StrictModel):
    identity: Identity
    sha256: Sha256


class ManifestShard(StrictModel):
    path: str
    sha256: Sha256
    bytes: Annotated[int, Field(gt=0, le=MAX_HUB_BYTES)]
    count: Annotated[int, Field(gt=0)]
    records: list[ManifestRecord]

    @model_validator(mode="after")
    def _counted(self) -> Self:
        if len(self.records) != self.count:
            raise ValueError("shard record count differs from its members")
        return self


class HubShards(StrictModel):
    runs: list[ManifestShard]
    observations: list[ManifestShard]


class HubManifest(StrictModel):
    """``daydream.hub.v3``: content-addressed shards with unique paths and logical identities per kind."""

    schema_version: Literal["daydream.hub.v3"]
    record_schemas: dict[str, list[str]]
    shards: HubShards

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if self.record_schemas != RECORD_SCHEMAS:
            raise ValueError("unknown record schemas")
        for kind in RECORD_SCHEMAS:
            shards: list[ManifestShard] = getattr(self.shards, kind)
            identities = [record.identity for shard in shards for record in shard.records]
            if (
                any(shard.path != f"{kind}/{shard.sha256}.jsonl" for shard in shards)
                or len({shard.path for shard in shards}) != len(shards)
                or len(set(identities)) != len(identities)
            ):
                raise ValueError("manifest paths or identities are not unique")
        return self


def parse_manifest(raw: bytes) -> Record:
    """Validate paths, schema versions and unique logical identities before any fetch."""
    if len(raw) > MAX_HUB_BYTES:
        raise StoreError("invalid_or_unknown_manifest")
    try:
        value = json.loads(raw)
        HubManifest.model_validate(value)
    except ValueError, TypeError, RecursionError:
        raise StoreError("invalid_or_unknown_manifest") from None
    return dict(value)


def manifest_members(manifest: Record, kind: str) -> dict[str, str]:
    """Map each published record's local file name to its record digest."""
    return {record_name(record["identity"]): record["sha256"] for shard in manifest["shards"][kind]
            for record in shard["records"]}


def record_identity(record: Record, kind: str) -> str:
    return str(record[_IDENTITY_FIELDS[kind]])


def validate_shard(data: bytes, shard: Record, kind: str) -> Iterator[Record]:
    """Yield each record after checking it against its manifest entry, one line at a time."""
    if len(data) != shard["bytes"] or sha256_hex(data) != shard["sha256"]:
        raise StoreError("shard_digest_mismatch")
    if data.count(b"\n") != shard["count"] or not data.endswith(b"\n"):
        raise StoreError("malformed_or_interrupted_shard")
    end = 0
    for member in shard["records"]:
        start, end = end, data.index(b"\n", end) + 1
        line = data[start:end]
        try:
            record = _PARSERS[kind](line)
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise StoreError("invalid_or_unknown_record_schema") from None
        if (record_identity(record, kind) != member["identity"] or sha256_hex(line[:-1]) != member["sha256"]
                or json_line(record) != line):
            raise StoreError("shard_record_identity_mismatch")
        yield record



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
