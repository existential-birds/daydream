"""A diagnostic dump is the run bundle's only destination at the finalization seam."""

import shutil
from pathlib import Path
from typing import Any

import pytest

from daydream.archive.errors import ArchiveFinalizationError, ArchivePublicationError
from daydream.run_config import RunConfig
from tests.test_archive import _setup_bundle, _strict_archive, _write_snapshot


def _contents(path: Path) -> dict[str, bytes]:
    return {str(file.relative_to(path)): file.read_bytes() for file in path.rglob("*") if file.is_file()}


def test_failed_dump_assembly_empties_stage_without_archiving(
    tmp_path: Path, archive_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, recorder = _setup_bundle(tmp_path)
    stage = tmp_path / "late"
    original = _contents(source)

    def finalize() -> None:
        # A real filesystem conflict inside the owned private stage fails the manifest write.
        (stage / "manifest.json" / "manifest.json").mkdir(parents=True)
        _strict_archive(
            target=source, session_id=recorder.session_id,
            config=RunConfig(target=str(source), dump_artifacts=str(stage)),
            write_snapshot=_write_snapshot(tmp_path / "evidence", recorder), dump_path=stage,
        )

    with pytest.raises(ArchiveFinalizationError, match="archive finalization failed") as raised:
        finalize()
    assert type(raised.value) is ArchiveFinalizationError
    assert isinstance(raised.value.__cause__, IsADirectoryError)
    assert _contents(stage) == {}
    assert stage.stat().st_mode & 0o777 == 0o700
    assert _contents(source) == original
    assert not (archive_dir / "runs").exists()
    assert not (archive_dir / "index.db").exists()

    # A stage that cannot be emptied holds a partial bundle, so the failure turns fatal before any merge.
    rmtree = shutil.rmtree

    def refuse_stage(path: Path, *args: Any, **kwargs: Any) -> None:
        if Path(path) == stage:
            raise PermissionError(path)
        rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", refuse_stage)
    with pytest.raises(ArchivePublicationError, match="failed dump stage could not be discarded") as fatal:
        finalize()
    assert isinstance(fatal.value.__cause__, IsADirectoryError)
    assert (stage / "manifest.json").is_dir() and _contents(stage)
