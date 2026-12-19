
from functools import wraps
from pathlib import Path

import pytest
from daydream_research.store import LocalRecordStore

from daydream.run_record.stream import DEFAULT_MAX_RECORD_BYTES
from research_tests.harness import FakeDatasetHub
from tests.conftest import _hermetic_environment, dataset_store, workspaces_root  # noqa: F401


@pytest.fixture(autouse=True)
def research_store(dataset_store: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    initialize = LocalRecordStore.__init__
    @wraps(initialize)
    def isolated(self: LocalRecordStore, root: Path, *, max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES) -> None:
        if Path(root).expanduser().absolute() == (Path.home() / ".daydream" / "dataset").absolute():
            root = dataset_store
        initialize(self, root, max_record_bytes=max_record_bytes)
    monkeypatch.setattr(LocalRecordStore, "__init__", isolated)
    return dataset_store
@pytest.fixture(autouse=True)
def dataset_hub(monkeypatch: pytest.MonkeyPatch) -> FakeDatasetHub:
    monkeypatch.delenv("DAYDREAM_TRAJECTORY_HUB_REPO", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeDatasetHub()
    monkeypatch.setattr("daydream_research.dataset_hub.HfDatasetHub", lambda: hub)
    return hub
