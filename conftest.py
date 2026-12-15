"""Root conftest: one network guard for every testpath, installed before any test module loads (#2164)."""

from tests.harness.network_guard import pytest_configure  # noqa: F401 - pytest hook
