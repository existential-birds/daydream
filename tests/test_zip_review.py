"""scripts/zip-review.sh passes archive paths to python3 as data, never as program source."""

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from daydream.evidence.models import RUN_DOCUMENT_NAME
from tests.harness.git_helpers import git, init_repo
from tests.harness.trajectory import evidence_document

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "zip-review.sh"
# Interpolated into a python3 -c program, this directory name would write python-source-ran.
PYTHON_SHAPED_DIR = "archive'+(__import__('pathlib').Path('python-source-ran').write_text('executed') and '')+'"


@pytest.mark.parametrize("source", ["manifest", "trajectory"])
def test_zip_review_treats_archive_paths_as_data(tmp_path: Path, source: str) -> None:
    run_dir = tmp_path / PYTHON_SHAPED_DIR / "runs" / "run-id"
    run_dir.mkdir(parents=True)
    (run_dir / "review-output.md").write_text("review\n")
    extra = None
    if source == "manifest":
        (run_dir / "manifest.json").write_text(json.dumps({"git": {"branch": "team/from-manifest"}}))
    else:
        init_repo(tmp_path / "target-repo")
        git(tmp_path / "target-repo", "checkout", "-b", "team/from-trajectory")
        extra = {"target_dir": str(tmp_path / "target-repo")}
    (run_dir / RUN_DOCUMENT_NAME).write_bytes(evidence_document("run-id", session_id="run-id", extra=extra))

    result = subprocess.run([str(SCRIPT), str(tmp_path / PYTHON_SHAPED_DIR)], cwd=tmp_path, capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert f"Output: from-{source}.zip" in result.stdout
    with zipfile.ZipFile(tmp_path / f"from-{source}.zip") as zf:
        assert {RUN_DOCUMENT_NAME, "review-output.md"} <= {Path(name).name for name in zf.namelist()}
    assert not (tmp_path / "python-source-ran").exists()
    assert not (tmp_path / "run-id.zip").exists()
