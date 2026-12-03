"""Offline tests must never read or replace the operator's platform credentials."""

import os
from pathlib import Path

import pytest

from emg_client.cloud import auth_client
from tests.test_s013_cloud_integration import MemoryCredentials

if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["SystemRoot"]) / "Fonts"))


@pytest.fixture(autouse=True)
def isolated_default_credentials(monkeypatch):
    monkeypatch.setattr(auth_client, "_default_credentials", MemoryCredentials)
