"""Offline tests must never read or replace the operator's platform credentials."""

import pytest

from emg_client.cloud import auth_client
from tests.test_s013_cloud_integration import MemoryCredentials


@pytest.fixture(autouse=True)
def isolated_default_credentials(monkeypatch):
    monkeypatch.setattr(auth_client, "_default_credentials", MemoryCredentials)
