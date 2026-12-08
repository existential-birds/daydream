"""Research tests share the core suite's isolation and add an offline Hub and home-store redirect."""

from functools import wraps
from pathlib import Path

import pytest
from daydream_research.store import LocalRecordStore

from daydream.run_record.stream import DEFAULT_MAX_RECORD_BYTES
from research_tests.harness.dataset_hub import FakeDatasetHub
from tests.conftest import (  # noqa: F401 - re-registered core isolation fixtures
    _hermetic_skill_availability,
    _isolate_github_app_env,
    _isolate_github_cli,
    _isolate_trace_environment,
    _reset_trajectory_recorder,
    dataset_store,
    workspaces_root,
)


@pytest.fixture(autouse=True)
def research_store(dataset_store: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811 - core fixture
    """Point the record store's home default at the core fixture's isolated destination."""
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
    """Do not inherit destinations or credentials; Hub work stays offline. SDK contract tests patch _load_hf."""
    monkeypatch.delenv("DAYDREAM_TRAJECTORY_HUB_REPO", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeDatasetHub()
    monkeypatch.setattr("daydream_research.dataset_hub.HfDatasetHub", lambda: hub)
    return hub
